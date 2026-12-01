function [archive, archive_vals, run_stats] = MEC_DGAPO(fitness_fcn, nvars_size, lb, ub, pop_size, max_iter, repair_fcn, options)
    % MEC_DGAPO
    % MEC-oriented decomposition-guided artificial protozoa optimizer.
    % APO dormancy/reproduction/foraging operators are retained, while
    % Pareto dominance, crowding-aware acceptance, and MEC-aware candidate
    % generation improve search pressure without random scalar weights.

    if nargin < 7
        repair_fcn = [];
    end
    if nargin < 8 || isempty(options)
        options = struct();
    end
    options = apply_default_options_v2(options);
    options = resolve_dynamic_options_v2(options, nvars_size, lb, ub);

    ps = pop_size;
    np = options.num_neighbor_pairs;
    max_archive_size = options.max_archive_size;
    max_nfe = options.max_nfe;
    max_zero_nfe_iterations = options.max_consecutive_zero_nfe_iterations;
    if max_nfe < ps
        error('MEC_DGAPO:maxNFETooSmall', 'max_nfe must be at least pop_size.');
    end
    assert(isscalar(max_zero_nfe_iterations) && ...
        isfinite(max_zero_nfe_iterations) && max_zero_nfe_iterations >= 1 && ...
        max_zero_nfe_iterations == floor(max_zero_nfe_iterations), ...
        'MEC_DGAPO:InvalidNFEStallLimit', ...
        ['max_consecutive_zero_nfe_iterations must be a positive ' ...
        'integer.']);

    population = cell(1, ps);
    pop_vals = zeros(ps, 2);
    nfe = 0;
    skipped_evaluations = 0;
    unchanged_skipped_evaluations = 0;
    global_cache_hits = 0;
    candidate_evaluation_requests = 0;
    if options.enable_global_repair_cache
        objective_cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
    else
        objective_cache = [];
    end

    for i = 1:ps
        x = random_protozoa(nvars_size, lb, ub, i, ps);
        if ~isempty(repair_fcn)
            x = repair_fcn(x);
        end
        population{i} = x;
        [pop_vals(i, :), was_cached, objective_cache] = evaluate_with_repair_cache( ...
            x, fitness_fcn, objective_cache, options.enable_global_repair_cache);
        if was_cached
            global_cache_hits = global_cache_hits + 1;
        else
            nfe = nfe + 1;
        end
    end

    archive = {};
    archive_vals = [];
    [archive, archive_vals] = update_archive(archive, archive_vals, population, pop_vals, max_archive_size);
    best_archive_score = current_archive_score(archive_vals);
    stagnation_counter = 0;
    ideal_point = min(pop_vals, [], 1);
    if options.enable_decomposition_guidance
        weight_vectors = generate_decomposition_weights(ps);
        weight_neighbors = build_decomposition_neighbors(weight_vectors, options.decomposition_neighbor_size);
    else
        weight_vectors = [];
        weight_neighbors = [];
    end

    iterations_completed = 0;
    decomposition_replacements = 0;
    directional_leader_attempts = 0;
    intensification_attempts = 0;
    large_scale_graft_attempts = 0;
    backbone_intensification_attempts = 0;
    adaptive_weight_updates = 0;
    adaptive_focus_assignments = 0;
    consecutive_zero_nfe_iterations = 0;
    iter = 2;
    while true
        if isfinite(max_nfe)
            if nfe >= max_nfe
                break;
            end
        elseif iter > max_iter
            break;
        end
        nfe_at_iteration_start = nfe;
        progress = calculate_progress(iter, max_iter, nfe, max_nfe);
        if options.enable_decomposition_guidance
            if options.enable_adaptive_sparse_weights && ...
                    mod(iter - 2, options.adaptive_weight_update_interval) == 0 && ...
                    size(archive_vals, 1) >= options.adaptive_weight_min_archive
                [weight_vectors, focus_count] = adapt_weights_to_sparse_front( ...
                    archive_vals, ps, options.adaptive_weight_fraction);
                weight_neighbors = build_decomposition_neighbors(weight_vectors, ...
                    options.decomposition_neighbor_size);
                adaptive_weight_updates = adaptive_weight_updates + 1;
                adaptive_focus_assignments = adaptive_focus_assignments + focus_count;
            end
            decomp_span = decomposition_span(pop_vals, archive_vals, ideal_point);
            scalar_scores = decomposition_scalar_scores(pop_vals, weight_vectors, ideal_point, decomp_span);
        else
            order = population_rank_order(pop_vals);
            population = population(order);
            pop_vals = pop_vals(order, :);
            scalar_scores = scalar_rank_score(pop_vals);
            decomp_span = [];
        end
        stagnation_ratio = min(1, stagnation_counter / options.stagnation_window);
        pf = compute_pf_ratio(progress, stagnation_ratio, options);
        dorm_rep_count = max(1, ceil(ps * pf));
        ri = randperm(ps, dorm_rep_count);

        new_population = population;
        new_vals = pop_vals;
        budget_exhausted = false;

        for i = 1:ps
            if nfe >= max_nfe
                budget_exhausted = true;
                break;
            end
            x_i = population{i};
            obj_i = pop_vals(i, :);

            if ismember(i, ri)
                pdr = compute_dormancy_probability(i, ps, progress, stagnation_ratio, options);
                if choose_dormancy_branch(pdr, options)
                    cand = apo_dormancy(x_i, lb, ub, progress, stagnation_ratio);
                else
                    if rand < options.reproduction_activation_prob
                        cand = apo_reproduction(x_i, lb, ub, progress, stagnation_ratio);
                    else
                        cand = x_i;
                    end
                end
            else
                f = compute_foraging_gain(progress, stagnation_ratio);
                mf = mapping_mask(size(x_i), max(1, ceil(numel(x_i) * i / ps)));
                pah = compute_autotroph_probability(progress, stagnation_ratio, options);
                if choose_autotroph_branch(pah, options)
                    cand = apo_autotroph(population, pop_vals, scalar_scores, i, np, f, mf);
                else
                    cand = apo_heterotroph(population, pop_vals, scalar_scores, i, np, f, mf, progress, options);
                end
            end

            if options.enable_decomposition_guidance && ...
                    options.enable_directional_leader && ...
                    rand < options.decomposition_leader_prob
                leader = select_decomposition_leader(archive, archive_vals, population, pop_vals, ...
                    weight_vectors(i, :), ideal_point, decomp_span);
                cand = decomposition_guided_mix(cand, x_i, leader, lb, ub, progress, options);
                directional_leader_attempts = directional_leader_attempts + 1;
            end

            if options.enable_large_scale_guidance && rand < large_scale_graft_probability(progress, stagnation_ratio, options)
                leader = select_large_scale_leader(archive, archive_vals, population, pop_vals, progress);
                cand = large_scale_elite_graft(cand, leader, lb, ub, progress, options);
                large_scale_graft_attempts = large_scale_graft_attempts + 1;
            end

            cand = round(clip_to_bounds_v2(cand, lb, ub));
            if options.enable_mec_edge_intensification && rand < edge_intensification_probability(progress, stagnation_ratio, options)
                cand = mec_edge_intensify(cand, lb, ub, progress, options);
                cand = round(clip_to_bounds_v2(cand, lb, ub));
                intensification_attempts = intensification_attempts + 1;
            end
            if options.enable_mec_backbone_intensification && rand < backbone_intensification_probability(progress, stagnation_ratio, options)
                cand = mec_backbone_intensify(cand, lb, ub, progress, options);
                cand = round(clip_to_bounds_v2(cand, lb, ub));
                backbone_intensification_attempts = backbone_intensification_attempts + 1;
            end
            if ~isempty(repair_fcn)
                cand = repair_fcn(cand);
            end

            candidate_evaluation_requests = candidate_evaluation_requests + 1;
            % Discrete operators and repair can map a candidate back to its
            % parent. Reuse the known objectives instead of simulating the
            % same feasible deployment again.
            if options.enable_unchanged_skip && isequal(cand, x_i)
                cand_obj = obj_i;
                skipped_evaluations = skipped_evaluations + 1;
                unchanged_skipped_evaluations = unchanged_skipped_evaluations + 1;
            else
                [cand_obj, was_cached, objective_cache] = evaluate_with_repair_cache( ...
                    cand, fitness_fcn, objective_cache, options.enable_global_repair_cache);
                if was_cached
                    skipped_evaluations = skipped_evaluations + 1;
                    global_cache_hits = global_cache_hits + 1;
                else
                    nfe = nfe + 1;
                end
            end
            ideal_point = min(ideal_point, cand_obj);

            if options.enable_decomposition_guidance
                accepted = accept_candidate_decomposition(cand_obj, obj_i, archive_vals, progress, ...
                    weight_vectors(i, :), ideal_point, decomp_span, options);
            else
                accepted = accept_candidate_v2(cand_obj, obj_i, archive_vals, progress);
            end

            if accepted
                new_population{i} = cand;
                new_vals(i, :) = cand_obj;
            end

            if options.enable_decomposition_guidance && options.enable_decomposition_neighbor_update
                [new_population, new_vals, replaced_count] = update_decomposition_neighbors( ...
                    new_population, new_vals, cand, cand_obj, weight_vectors, ...
                    weight_neighbors(i, :), ideal_point, decomp_span, options);
                decomposition_replacements = decomposition_replacements + replaced_count;
            end
        end

        population = new_population;
        pop_vals = new_vals;
        ideal_point = min([ideal_point; pop_vals], [], 1);
        [archive, archive_vals] = update_archive(archive, archive_vals, population, pop_vals, max_archive_size);
        iterations_completed = iter - 1;
        [best_archive_score, stagnation_counter] = ...
            update_stagnation_state(best_archive_score, stagnation_counter, archive_vals, options);

        if nfe == nfe_at_iteration_start && ~budget_exhausted
            consecutive_zero_nfe_iterations = consecutive_zero_nfe_iterations + 1;
        else
            consecutive_zero_nfe_iterations = 0;
        end
        if isfinite(max_nfe) && ...
                consecutive_zero_nfe_iterations >= max_zero_nfe_iterations
            error('MEC_DGAPO:NFEStalled', ...
                ['Finite-NFE execution made zero actual-evaluation progress ' ...
                'for %d consecutive complete update iterations.'], ...
                max_zero_nfe_iterations);
        end

        if mod(iter, 10) == 0
            if isfinite(max_nfe)
                fprintf('Iteration %d, NFE %d/%d, Archive Size: %d\n', ...
                    iter, nfe, max_nfe, numel(archive));
            else
                fprintf('Iteration %d/%d, Archive Size: %d\n', ...
                    iter, max_iter, numel(archive));
            end
        end
        if budget_exhausted
            break;
        end
        iter = iter + 1;
    end

    if isfinite(max_nfe) && nfe ~= max_nfe
        error('MEC_DGAPO:FiniteNFEBudgetNotReached', ...
            'Finite-NFE execution returned %d evaluations; expected %d.', ...
            nfe, max_nfe);
    end

    run_stats = struct();
    run_stats.nfe = nfe;
    run_stats.skipped_evaluations = skipped_evaluations;
    run_stats.unchanged_skipped_evaluations = unchanged_skipped_evaluations;
    run_stats.global_cache_hits = global_cache_hits;
    if options.enable_global_repair_cache
        run_stats.cache_entries = objective_cache.Count;
    else
        run_stats.cache_entries = 0;
    end
    run_stats.candidate_evaluation_requests = candidate_evaluation_requests;
    run_stats.skip_ratio = skipped_evaluations / max(candidate_evaluation_requests, 1);
    run_stats.iterations_completed = iterations_completed;
    run_stats.max_nfe = max_nfe;
    run_stats.nfe_budget_reached = isfinite(max_nfe) && nfe == max_nfe;
    run_stats.max_consecutive_zero_nfe_iterations = max_zero_nfe_iterations;
    run_stats.consecutive_zero_nfe_iterations_at_exit = ...
        consecutive_zero_nfe_iterations;
    run_stats.enable_decomposition_guidance = options.enable_decomposition_guidance;
    run_stats.enable_directional_leader = options.enable_directional_leader;
    run_stats.enable_adaptive_sparse_weights = options.enable_adaptive_sparse_weights;
    run_stats.enable_global_repair_cache = options.enable_global_repair_cache;
    run_stats.enable_decomposition_neighbor_update = options.enable_decomposition_neighbor_update;
    run_stats.enable_unchanged_skip = options.enable_unchanged_skip;
    run_stats.decomposition_neighbor_size = options.decomposition_neighbor_size;
    run_stats.decomposition_max_neighbor_replacements = options.decomposition_max_neighbor_replacements;
    run_stats.decomposition_leader_prob = options.decomposition_leader_prob;
    run_stats.decomposition_mix_min = options.decomposition_mix_min;
    run_stats.decomposition_mix_max = options.decomposition_mix_max;
    run_stats.decomposition_accept_margin = options.decomposition_accept_margin;
    run_stats.enable_large_scale_guidance = options.enable_large_scale_guidance;
    run_stats.enable_mec_edge_intensification = options.enable_mec_edge_intensification;
    run_stats.enable_mec_backbone_intensification = options.enable_mec_backbone_intensification;
    run_stats.decomposition_replacements = decomposition_replacements;
    run_stats.directional_leader_attempts = directional_leader_attempts;
    run_stats.adaptive_weight_updates = adaptive_weight_updates;
    run_stats.adaptive_focus_assignments = adaptive_focus_assignments;
    run_stats.intensification_attempts = intensification_attempts;
    run_stats.large_scale_graft_attempts = large_scale_graft_attempts;
    run_stats.backbone_intensification_attempts = backbone_intensification_attempts;
end

function progress = calculate_progress(iter, max_iter, nfe, max_nfe)
    if isfinite(max_nfe)
        progress = min(1, nfe / max(max_nfe, 1));
    else
        progress = iter / max_iter;
    end
end

function x = random_protozoa(nvars_size, lb, ub, protozoa_idx, total_protozoa)
    if nargin < 4
        protozoa_idx = [];
    end
    if nargin < 5
        total_protozoa = [];
    end

    if is_mec_style_bounds(lb, ub)
        if ~isempty(protozoa_idx) && ~isempty(total_protozoa)
            mode = mod(protozoa_idx - 1, 5) + 1;
            x = seeded_mec_protozoa(nvars_size, lb, ub, mode, protozoa_idx, total_protozoa);
        elseif rand < 0.35
            x = seeded_mec_protozoa(nvars_size, lb, ub, randi(5), 1, 1);
        else
            x = lb + rand(nvars_size) .* (ub - lb);
            x = round(x);
        end
    else
        x = lb + rand(nvars_size) .* (ub - lb);
        x = round(x);
    end
end

function x = seeded_mec_protozoa(nvars_size, lb, ub, mode, protozoa_idx, total_protozoa)
    x = zeros(nvars_size);
    if size(x, 1) <= 1
        x = lb + rand(nvars_size) .* (ub - lb);
        x = round(x);
        return;
    end

    n_sites = size(x, 2);
    service_rows = 2:size(x, 1);
    n_services = numel(service_rows);
    site_capacity = sum(ub(service_rows, :), 1);
    [~, capacity_order] = sort(site_capacity, 'descend');
    core_count = max(1, ceil(0.30 * n_sites));
    core_cols = capacity_order(1:core_count);
    edge_cols = setdiff(1:n_sites, core_cols, 'stable');
    if isempty(edge_cols)
        edge_cols = 1:n_sites;
    end

    priority_rows = priority_service_rows(n_services);
    low_rows = setdiff(service_rows, priority_rows, 'stable');
    coverage = 0.25 + 0.55 * (protozoa_idx / max(total_protozoa, 1));
    edge_count = max(1, ceil(coverage * numel(edge_cols)));
    core_active_count = max(1, ceil((0.35 + 0.25 * rand()) * numel(core_cols)));

    switch mode
        case 1
            x = fill_seed_block(x, lb, ub, edge_cols, priority_rows, 0.35, 0.70);
        case 2
            x = fill_seed_block(x, lb, ub, core_cols, service_rows, 0.30, 0.65);
        case 3
            selected_edge = sample_columns(edge_cols, edge_count);
            selected_core = sample_columns(core_cols, core_active_count);
            x = fill_seed_block(x, lb, ub, selected_edge, priority_rows, 0.45, 0.85);
            x = fill_seed_block(x, lb, ub, selected_core, service_rows, 0.20, 0.50);
        case 4
            selected_cols = sample_columns(1:n_sites, max(1, ceil(0.55 * n_sites)));
            x = fill_seed_block(x, lb, ub, selected_cols, service_rows, 0.25, 0.75);
        otherwise
            selected_cols = sample_columns([edge_cols, core_cols], max(1, ceil(0.30 * n_sites)));
            low_count = min(numel(low_rows), max(1, ceil(0.25 * n_services)));
            if isempty(low_rows)
                mixed_rows = priority_rows;
            else
                mixed_rows = unique([priority_rows, low_rows(randperm(numel(low_rows), low_count))]);
            end
            x = fill_seed_block(x, lb, ub, selected_cols, mixed_rows, 0.15, 0.45);
    end

    jitter_mask = rand(size(x)) < 0.04;
    jitter_mask(1, :) = false;
    jitter = randi([-1, 1], size(x));
    x(jitter_mask) = x(jitter_mask) + jitter(jitter_mask);
    x = round(clip_to_bounds_v2(x, lb, ub));
    x(1, :) = double(any(x(2:end, :) > 0, 1));
end

function rows = priority_service_rows(n_services)
    service_idx = unique([1:min(2, n_services), min(6, n_services)]);
    rows = service_idx + 1;
end

function cols = sample_columns(pool, count)
    pool = unique(pool, 'stable');
    if isempty(pool)
        cols = [];
        return;
    end
    count = min(numel(pool), max(1, count));
    cols = pool(randperm(numel(pool), count));
end

function x = fill_seed_block(x, lb, ub, cols, rows, min_frac, max_frac)
    for c = cols
        for r = rows
            upper = floor(ub(r, c));
            lower = ceil(lb(r, c));
            if upper <= lower
                x(r, c) = max(x(r, c), lower);
                continue;
            end
            frac = min_frac + (max_frac - min_frac) * rand();
            value = max(1, round(frac * upper));
            x(r, c) = max(x(r, c), min(upper, max(lower, value)));
        end
    end
end

function tf = is_mec_style_bounds(lb, ub)
    tf = size(lb, 1) > 1 && ...
         ~isscalar(lb) && ~isscalar(ub) && ...
         all(lb(1, :) == 0) && all(ub(1, :) == 1);
end

function order = population_rank_order(pop_vals)
    score = scalar_rank_score(pop_vals);
    [~, order] = sort(score, 'ascend');
end

function score = scalar_rank_score(obj_vals)
    norm_vals = normalize_objectives_v2(obj_vals);
    crowd = calculate_crowding_distance(obj_vals);
    finite_crowd = crowd(isfinite(crowd));
    if isempty(finite_crowd)
        crowd_bonus = zeros(size(crowd));
    else
        crowd(~isfinite(crowd)) = max(finite_crowd) + 1;
        crowd_bonus = crowd - min(crowd);
        if max(crowd_bonus) > 0
            crowd_bonus = crowd_bonus / max(crowd_bonus);
        end
    end
    score = mean(norm_vals, 2) - 0.08 * crowd_bonus;
end

function cand = apo_dormancy(x_i, lb, ub, progress, stagnation_ratio)
    cand = x_i;
    if isempty(x_i)
        return;
    end

    [n_rows, n_cols] = size(x_i);
    if n_cols <= 1
        cand = random_protozoa(size(x_i), lb, ub);
        return;
    end

    sleep_ratio = max(0.06, 0.18 * (1 - progress) + 0.05 + 0.14 * stagnation_ratio);
    n_sleep_cols = max(1, ceil(sleep_ratio * n_cols));
    sleep_cols = randperm(n_cols, n_sleep_cols);

    rand_block = random_protozoa([n_rows, n_sleep_cols], local_block_lb(lb, sleep_cols), local_block_ub(ub, sleep_cols));
    cand(:, sleep_cols) = rand_block;

    if n_rows > 2
        service_rows = 2:n_rows;
        n_reset_services = max(1, ceil((0.08 + 0.10 * (1 - progress) + 0.10 * stagnation_ratio) * numel(service_rows)));
        chosen_rows = service_rows(randperm(numel(service_rows), min(n_reset_services, numel(service_rows))));

        for idx = 1:numel(chosen_rows)
            r = chosen_rows(idx);
            active_cols = sleep_cols(randperm(numel(sleep_cols), max(1, ceil(0.5 * numel(sleep_cols)))));
            for cc = active_cols
                cand(r, cc) = bounded_random(local_lb(lb, r, cc), local_ub(ub, r, cc), progress);
            end
        end
    end

    if n_rows > 1
        cand(1, :) = x_i(1, :);
        cand(1, sleep_cols) = double(any(cand(2:end, sleep_cols) > 0, 1));
    end
end

function cand = apo_reproduction(x_i, lb, ub, progress, stagnation_ratio)
    cand = x_i;
    if size(x_i, 1) <= 1
        ref = random_protozoa(size(x_i), lb, ub);
        active_count = max(1, ceil((0.03 + 0.06 * (1 - progress)) * numel(x_i)));
        mask = mapping_mask(size(x_i), active_count);
        cand = x_i + 0.08 * (ref - x_i) .* mask;
        return;
    end

    service_rows = 2:size(x_i, 1);
    service_block = cand(service_rows, :);
    active_cols = find(sum(service_block, 1) > 0);

    move_prob = 0.50 + 0.10 * stagnation_ratio;
    swap_prob = 0.30;

    if ~isempty(active_cols) && rand < move_prob
        service_sums = sum(service_block, 2);
        donor_services = find(service_sums > 0);
        if ~isempty(donor_services)
            s_rel = donor_services(randi(numel(donor_services)));
            donor_cols = find(service_block(s_rel, :) > 0);
            if ~isempty(donor_cols)
                donor_col = donor_cols(randi(numel(donor_cols)));
                recv_pool = setdiff(1:size(service_block, 2), donor_col);
                if ~isempty(recv_pool)
                    recv_col = recv_pool(randi(numel(recv_pool)));
                    cand(service_rows(s_rel), donor_col) = cand(service_rows(s_rel), donor_col) - 1;
                    cand(service_rows(s_rel), recv_col) = cand(service_rows(s_rel), recv_col) + 1;
                end
            end
        end
    elseif ~isempty(active_cols) && rand < move_prob + swap_prob
        site_col = active_cols(randi(numel(active_cols)));
        present_rows = service_rows(cand(service_rows, site_col) > 0);
        absent_rows = setdiff(service_rows, present_rows);
        if ~isempty(present_rows) && ~isempty(absent_rows)
            donor_row = present_rows(randi(numel(present_rows)));
            recv_row = absent_rows(randi(numel(absent_rows)));
            cand(donor_row, site_col) = cand(donor_row, site_col) - 1;
            cand(recv_row, site_col) = cand(recv_row, site_col) + 1;
        end
    else
        ref = random_protozoa(size(x_i), lb, ub);
        active_count = max(1, ceil((0.02 + 0.05 * (1 - progress) + 0.04 * stagnation_ratio) * numel(service_block)));
        mask = zeros(size(cand));
        local_mask = mapping_mask(size(service_block), active_count);
        mask(service_rows, :) = local_mask;
        step_scale = 0.05 + 0.08 * (1 - progress) + 0.04 * stagnation_ratio;
        cand = x_i + step_scale * (ref - x_i) .* mask;
    end

    cand(1, :) = double(any(cand(2:end, :) > 0, 1));
end

function cand = apo_autotroph(population, ~, scalar_scores, i, np, f, mf)
    ps = numel(population);
    x_i = population{i};
    j = randi(ps);
    epn = zeros([np, size(x_i)]);

    for k = 1:np
        [km, kp] = paired_neighbor_indices(i, ps, k);
        wa = exp(-abs(scalar_scores(km) / (scalar_scores(kp) + eps)));
        epn(k, :, :) = wa * (population{km} - population{kp});
    end

    neigh = squeeze(mean(epn, 1));
    if ~isequal(size(neigh), size(x_i))
        neigh = reshape(neigh, size(x_i));
    end
    cand = x_i + f * (population{j} - x_i + neigh) .* mf;
end

function cand = apo_heterotroph(population, ~, scalar_scores, i, np, f, mf, progress, ~)
    ps = numel(population);
    x_i = population{i};
    epn = zeros([np, size(x_i)]);

    for k = 1:np
        imk = max(1, i - k);
        ipk = min(ps, i + k);
        wh = exp(-abs(scalar_scores(imk) / (scalar_scores(ipk) + eps)));
        epn(k, :, :) = wh * (population{imk} - population{ipk});
    end

    neigh = squeeze(mean(epn, 1));
    if ~isequal(size(neigh), size(x_i))
        neigh = reshape(neigh, size(x_i));
    end

    flag = sign(rand - 0.5);
    if flag == 0
        flag = 1;
    end
    x_near = (1 + flag * rand(size(x_i)) * (1 - progress)) .* x_i;
    step_term = (x_near - x_i + neigh) .* mf;

    cand = x_i + f * step_term;
end

function tf = choose_dormancy_branch(pdr, options)
    if options.enable_dormancy && options.enable_reproduction
        tf = rand < pdr;
    elseif options.enable_dormancy
        tf = true;
    elseif options.enable_reproduction
        tf = false;
    else
        tf = true;
    end
end

function tf = choose_autotroph_branch(pah, options)
    if options.enable_autotroph && options.enable_heterotroph
        tf = rand < pah;
    elseif options.enable_autotroph
        tf = true;
    elseif options.enable_heterotroph
        tf = false;
    else
        tf = true;
    end
end

function [km, kp] = paired_neighbor_indices(i, ps, k)
    if i == 1
        km = i;
        kp = min(ps, i + k);
    elseif i == ps
        km = max(1, i - k);
        kp = i;
    else
        km = max(1, i - k);
        kp = min(ps, i + k);
    end
end

function mask = mapping_mask(sz, active_count)
    mask = zeros(sz);
    active_count = min(active_count, numel(mask));
    idx = randperm(numel(mask), active_count);
    mask(idx) = 1;
end

function W = generate_decomposition_weights(pop_size)
    if pop_size <= 1
        W = [0.5, 0.5];
        return;
    end
    w_profit = linspace(0, 1, pop_size)';
    W = [w_profit, 1 - w_profit];
    W(W == 0) = 1e-6;
end

function [W, focus_count] = adapt_weights_to_sparse_front(archive_vals, pop_size, focus_fraction)
    W = generate_decomposition_weights(pop_size);
    focus_count = min(pop_size - 1, max(1, round(pop_size * focus_fraction)));
    if size(archive_vals, 2) ~= 2 || size(archive_vals, 1) < 2 || focus_count < 1
        focus_count = 0;
        return;
    end

    norm_vals = normalize_objectives_v2(unique(archive_vals, 'rows'));
    norm_vals = sortrows(norm_vals, 1);
    if size(norm_vals, 1) < 2
        focus_count = 0;
        return;
    end
    gaps = sqrt(sum(diff(norm_vals, 1, 1) .^ 2, 2));
    [~, gap_order] = sort(gaps, 'descend');
    midpoints = 0.5 * (norm_vals(1:end-1, :) + norm_vals(2:end, :));
    focus_weights = zeros(focus_count, 2);
    for k = 1:focus_count
        midpoint = midpoints(gap_order(1 + mod(k - 1, numel(gap_order))), :);
        denominator = max(sum(midpoint), 1e-9);
        focus_weights(k, :) = [midpoint(2), midpoint(1)] / denominator;
    end
    focus_weights = max(focus_weights, 1e-6);
    anchor_count = pop_size - focus_count;
    anchors = generate_decomposition_weights(anchor_count);
    W = sortrows([anchors; focus_weights], 1);
end

function B = build_decomposition_neighbors(W, neighbor_size)
    n = size(W, 1);
    neighbor_size = min(n, max(1, neighbor_size));
    dist = zeros(n, n);
    for i = 1:n
        diff = W - W(i, :);
        dist(i, :) = sqrt(sum(diff .^ 2, 2));
    end
    [~, order] = sort(dist, 2, 'ascend');
    B = order(:, 1:neighbor_size);
end

function span = decomposition_span(pop_vals, archive_vals, ideal_point)
    if isempty(archive_vals)
        combined = pop_vals;
    else
        combined = [pop_vals; archive_vals];
    end
    span = max(combined, [], 1) - ideal_point;
    span(span <= 1e-9) = 1;
end

function scores = decomposition_scalar_scores(vals, weights, ideal_point, span)
    scaled = abs(vals - ideal_point) ./ max(span, 1e-9);
    scores = max(max(weights, 1e-6) .* scaled, [], 2);
end

function g = normalized_tchebycheff(obj, weight, ideal_point, span)
    weight = max(weight, 1e-6);
    scaled = abs(obj - ideal_point) ./ max(span, 1e-9);
    g = max(weight .* scaled);
end

function leader = select_decomposition_leader(archive, archive_vals, population, pop_vals, weight, ideal_point, span)
    if ~isempty(archive_vals)
        vals = archive_vals;
        pool = archive;
    else
        vals = pop_vals;
        pool = population;
    end

    scaled = abs(vals - ideal_point) ./ max(span, 1e-9);
    scores = max(scaled .* max(weight, 1e-6), [], 2);
    [~, best_idx] = min(scores);
    leader = pool{best_idx};
end

function cand = decomposition_guided_mix(cand, parent, leader, lb, ub, progress, options)
    if isempty(leader) || ~isequal(size(cand), size(leader))
        return;
    end
    mask_rate = options.decomposition_mix_min ...
        + (options.decomposition_mix_max - options.decomposition_mix_min) * (1 - 0.5 * progress);
    mask_rate = min(options.decomposition_mix_max, max(options.decomposition_mix_min, mask_rate));
    mask = rand(size(cand)) < mask_rate;
    if size(cand, 1) > 1
        mask(1, :) = false;
    end
    cand(mask) = leader(mask);

    drift_mask = rand(size(cand)) < 0.05 * (1 - progress);
    if size(cand, 1) > 1
        drift_mask(1, :) = false;
    end
    cand(drift_mask) = cand(drift_mask) + 0.20 * (leader(drift_mask) - parent(drift_mask));
    cand = clip_to_bounds_v2(cand, lb, ub);
end

function p = large_scale_graft_probability(progress, stagnation_ratio, options)
    p = options.large_scale_elite_graft_prob * (0.65 + 0.35 * (1 - progress)) ...
        + 0.06 * stagnation_ratio;
    p = min(0.55, max(0, p));
end

function leader = select_large_scale_leader(archive, archive_vals, population, pop_vals, progress)
    if ~isempty(archive_vals)
        vals = archive_vals;
        pool = archive;
    else
        vals = pop_vals;
        pool = population;
    end

    if size(vals, 1) == 1
        leader = pool{1};
        return;
    end

    choice = rand();
    if choice < 0.30
        [~, idx] = min(vals(:, 1));
    elseif choice < 0.60
        [~, idx] = min(vals(:, 2));
    else
        norm_vals = normalize_objectives_v2(vals);
        profit_weight = 0.42 + 0.10 * progress;
        delay_weight = 1 - profit_weight;
        crowd = calculate_crowding_distance(vals);
        finite_crowd = crowd(isfinite(crowd));
        if isempty(finite_crowd)
            crowd_bonus = zeros(size(crowd));
        else
            crowd(~isfinite(crowd)) = max(finite_crowd) + 1;
            crowd_bonus = crowd - min(crowd);
            if max(crowd_bonus) > 0
                crowd_bonus = crowd_bonus / max(crowd_bonus);
            end
        end
        score = profit_weight * norm_vals(:, 1) + delay_weight * norm_vals(:, 2) - 0.08 * crowd_bonus;
        [~, idx] = min(score);
    end
    leader = pool{idx};
end

function cand = large_scale_elite_graft(cand, leader, lb, ub, progress, options)
    if isempty(leader) || ~isequal(size(cand), size(leader)) || ~is_mec_style_bounds(lb, ub)
        return;
    end

    service_rows = 2:size(cand, 1);
    if isempty(service_rows)
        return;
    end

    core_cols = high_capacity_columns(ub, options.mec_backbone_core_fraction);
    edge_cols = setdiff(1:size(cand, 2), core_cols, 'stable');
    core_copy_count = max(1, ceil((0.08 + 0.10 * (1 - progress)) * numel(core_cols)));
    edge_copy_count = max(1, ceil(0.04 * numel(edge_cols)));
    cols = [sample_columns(core_cols, core_copy_count), sample_columns(edge_cols, edge_copy_count)];
    cand(service_rows, cols) = leader(service_rows, cols);

    priority_rows = priority_service_rows(numel(service_rows));
    row_copy_count = max(1, ceil(0.12 * size(cand, 2)));
    row_cols = sample_columns(1:size(cand, 2), row_copy_count);
    cand(priority_rows, row_cols) = max(cand(priority_rows, row_cols), leader(priority_rows, row_cols));
    cand = clip_to_bounds_v2(cand, lb, ub);
    cand(1, :) = double(any(cand(2:end, :) > 0, 1));
end

function p = edge_intensification_probability(progress, stagnation_ratio, options)
    p = options.mec_edge_intensification_prob * (0.55 + 0.45 * (1 - progress)) ...
        + 0.08 * stagnation_ratio;
    p = min(0.60, max(0, p));
end

function cand = mec_edge_intensify(cand, lb, ub, progress, options)
    if ~is_mec_style_bounds(lb, ub) || size(cand, 1) <= 2
        return;
    end

    service_rows = 2:size(cand, 1);
    n_services = numel(service_rows);
    site_capacity = sum(ub(service_rows, :), 1);
    threshold = median(site_capacity);
    edge_cols = find(site_capacity <= threshold);
    if isempty(edge_cols)
        edge_cols = 1:size(cand, 2);
    end

    priority_count = min(n_services, max(1, options.mec_priority_service_count));
    priority_rows = priority_service_rows(n_services);
    priority_rows = priority_rows(1:min(numel(priority_rows), priority_count + 1));
    target_count = max(1, ceil((0.04 + 0.08 * (1 - progress)) * numel(edge_cols)));
    target_cols = edge_cols(randperm(numel(edge_cols), min(target_count, numel(edge_cols))));

    for c = target_cols
        row = priority_rows(randi(numel(priority_rows)));
        if cand(row, c) < ub(row, c)
            cand(1, c) = 1;
            cand(row, c) = cand(row, c) + 1;
        end
    end

    if rand < options.mec_low_priority_trim_prob && n_services > numel(priority_rows)
        low_rows = setdiff(service_rows, priority_rows, 'stable');
        non_edge_cols = setdiff(1:size(cand, 2), edge_cols);
        if isempty(non_edge_cols)
            non_edge_cols = 1:size(cand, 2);
        end
        num_trims = max(1, ceil(0.02 * numel(cand)));
        for trim_iter = 1:num_trims
            c = non_edge_cols(randi(numel(non_edge_cols)));
            row = low_rows(randi(numel(low_rows)));
            if cand(row, c) > lb(row, c)
                cand(row, c) = cand(row, c) - 1;
            end
        end
    end

    cand(1, :) = double(any(cand(2:end, :) > 0, 1));
end

function p = backbone_intensification_probability(progress, stagnation_ratio, options)
    p = options.mec_backbone_intensification_prob * (0.70 + 0.30 * (1 - progress)) ...
        + 0.08 * stagnation_ratio;
    p = min(0.65, max(0, p));
end

function cand = mec_backbone_intensify(cand, lb, ub, progress, options)
    if ~is_mec_style_bounds(lb, ub) || size(cand, 1) <= 2
        return;
    end

    service_rows = 2:size(cand, 1);
    n_services = numel(service_rows);
    core_cols = high_capacity_columns(ub, options.mec_backbone_core_fraction);
    target_count = max(1, ceil((0.18 + 0.10 * (1 - progress)) * numel(core_cols)));
    target_cols = sample_columns(core_cols, target_count);

    priority_rows = priority_service_rows(n_services);
    service_totals = sum(cand(service_rows, :), 2);
    [~, scarce_order] = sort(service_totals, 'ascend');
    scarce_rows = service_rows(scarce_order(1:min(numel(scarce_order), options.mec_backbone_rows_per_site)));
    candidate_rows = unique([priority_rows, scarce_rows], 'stable');

    for c = target_cols
        rows_here = sample_columns(candidate_rows, min(numel(candidate_rows), options.mec_backbone_rows_per_site));
        for r = rows_here
            upper = floor(ub(r, c));
            if cand(r, c) < upper
                step = max(1, ceil(options.mec_backbone_unit_fraction * max(1, upper)));
                cand(r, c) = min(upper, cand(r, c) + step);
            end
        end
        cand(1, c) = double(any(cand(2:end, c) > 0));
    end
end

function cols = high_capacity_columns(ub, core_fraction)
    if size(ub, 1) <= 1
        cols = 1:size(ub, 2);
        return;
    end
    service_rows = 2:size(ub, 1);
    site_capacity = sum(ub(service_rows, :), 1);
    [~, order] = sort(site_capacity, 'descend');
    core_count = max(1, ceil(core_fraction * numel(order)));
    cols = order(1:core_count);
end

function accepted = accept_candidate_decomposition(obj_new, obj_old, archive_vals, progress, weight, ideal_point, span, options)
    if dominates(obj_new, obj_old)
        accepted = true;
        return;
    end
    if dominates(obj_old, obj_new)
        old_g = normalized_tchebycheff(obj_old, weight, ideal_point, span);
        new_g = normalized_tchebycheff(obj_new, weight, ideal_point, span);
        accepted = new_g < old_g * (1 - options.decomposition_accept_margin);
        return;
    end

    old_g = normalized_tchebycheff(obj_old, weight, ideal_point, span);
    new_g = normalized_tchebycheff(obj_new, weight, ideal_point, span);
    if new_g <= old_g * (1 - options.decomposition_accept_margin)
        accepted = true;
        return;
    end

    accepted = accept_candidate_v2(obj_new, obj_old, archive_vals, progress);
end

function [population, pop_vals, replaced_count] = update_decomposition_neighbors( ...
    population, pop_vals, cand, cand_obj, weights, neighbor_idx, ideal_point, span, options)

    replaced_count = 0;
    order = neighbor_idx(randperm(numel(neighbor_idx)));
    old_scaled = abs(pop_vals(order, :) - ideal_point) ./ max(span, 1e-9);
    old_scores = max(max(weights(order, :), 1e-6) .* old_scaled, [], 2);
    new_scaled = abs(cand_obj - ideal_point) ./ max(span, 1e-9);
    new_scores = max(max(weights(order, :), 1e-6) .* new_scaled, [], 2);
    for order_pos = 1:numel(order)
        idx = order(order_pos);
        if dominates(pop_vals(idx, :), cand_obj)
            continue;
        end
        if new_scores(order_pos) <= old_scores(order_pos) * (1 - options.decomposition_neighbor_margin)
            population{idx} = cand;
            pop_vals(idx, :) = cand_obj;
            replaced_count = replaced_count + 1;
        end
        if replaced_count >= options.decomposition_max_neighbor_replacements
            break;
        end
    end
end

function [obj, was_cached, cache] = evaluate_with_repair_cache(x, fitness_fcn, cache, enabled)
    was_cached = false;
    if ~enabled
        obj = fitness_fcn(x);
        return;
    end
    key = decision_cache_key(x);
    if isKey(cache, key)
        obj = cache(key);
        was_cached = true;
    else
        obj = fitness_fcn(x);
        cache(key) = obj;
    end
end

function key = decision_cache_key(x)
    key = sprintf('%dx%d|', size(x, 1), size(x, 2));
    key = [key, sprintf('%d,', round(x(:)))];
end

function accepted = accept_candidate_v2(obj_new, obj_old, archive_vals, progress)
    if dominates(obj_new, obj_old)
        accepted = true;
        return;
    end
    if dominates(obj_old, obj_new)
        accepted = false;
        return;
    end

    if isempty(archive_vals)
        pair_scores = mean(normalize_objectives_v2([obj_old; obj_new]), 2);
        accepted = pair_scores(2) <= pair_scores(1);
        return;
    end

    if ~is_dominated_by_archive(obj_new, archive_vals)
        accepted = true;
        return;
    end

    pool_scores = scalar_rank_score([archive_vals; obj_old; obj_new]);
    score_old = pool_scores(end - 1);
    score_new = pool_scores(end);

    if score_new <= score_old
        accepted = true;
        return;
    end

    crowd_old = crowd_gain_v2(obj_old, archive_vals);
    crowd_new = crowd_gain_v2(obj_new, archive_vals);
    min_gain = max(1e-9, 0.01 * (1 - progress) * max(crowd_old, 1e-9));
    accepted = crowd_new > crowd_old + min_gain;
    
end

function pf = compute_pf_ratio(progress, stagnation_ratio, options)
    pf = options.pf_min ...
        + options.pf_progress_weight * (1 - progress) ...
        + options.pf_stagnation_weight * stagnation_ratio;
    pf = min(options.pf_max, max(options.pf_min, pf));
end

function tf = is_dominated_by_archive(obj, archive_vals)
    tf = false;
    for i = 1:size(archive_vals, 1)
        if dominates(archive_vals(i, :), obj)
            tf = true;
            return;
        end
    end
end

function pdr = compute_dormancy_probability(i, ps, progress, stagnation_ratio, options)
    rank_term = 0.5 * (1 + cos((1 - i / ps) * pi));
    pdr = options.dormancy_base_prob ...
        + options.dormancy_rank_weight * rank_term ...
        + options.dormancy_stagnation_weight * stagnation_ratio ...
        - options.dormancy_progress_weight * progress;
    pdr = min(0.95, max(0.05, pdr));
end

function pah = compute_autotroph_probability(progress, stagnation_ratio, options)
    pah = options.autotroph_base_prob ...
        + options.autotroph_progress_weight * progress ...
        - options.autotroph_stagnation_weight * stagnation_ratio;
    pah = min(0.95, max(0.05, pah));
end

function f = compute_foraging_gain(progress, stagnation_ratio)
    base_gain = rand * (1 + cos(progress * pi));
    f = base_gain * (1 + 0.35 * stagnation_ratio) + 0.05 * stagnation_ratio;
end

function score = current_archive_score(archive_vals)
    if isempty(archive_vals)
        score = inf;
        return;
    end
    score = min(scalar_rank_score(archive_vals));
end

function [best_score, stagnation_counter] = update_stagnation_state(best_score, stagnation_counter, archive_vals, options)
    latest_score = current_archive_score(archive_vals);
    if latest_score + options.stagnation_tol < best_score
        best_score = latest_score;
        stagnation_counter = 0;
    else
        stagnation_counter = stagnation_counter + 1;
    end
end

function gain = crowd_gain_v2(candidate, archive_vals)
    diffs = sum(abs(archive_vals - candidate), 2);
    gain = min(diffs);
end

function vals = normalize_objectives_v2(vals)
    mins = min(vals, [], 1);
    spans = max(vals, [], 1) - mins;
    spans(spans == 0) = 1;
    vals = (vals - mins) ./ spans;
end

function x = clip_to_bounds_v2(x, lb, ub)
    x = max(lb, min(x, ub));
end

function block = local_block_lb(lb, cols)
    if isscalar(lb)
        block = lb;
    else
        block = lb(:, cols);
    end
end

function block = local_block_ub(ub, cols)
    if isscalar(ub)
        block = ub;
    else
        block = ub(:, cols);
    end
end

function v = local_lb(lb, r, c)
    if isscalar(lb)
        v = lb;
    else
        v = lb(r, c);
    end
end

function v = local_ub(ub, r, c)
    if isscalar(ub)
        v = ub;
    else
        v = ub(r, c);
    end
end

function v = bounded_random(lo, hi, progress)
    lo = round(lo);
    hi = round(hi);
    if hi <= lo
        v = lo;
        return;
    end

    % Early iterations allow wider regeneration; later iterations
    % concentrate on smaller values so dormancy becomes gentler.
    width = hi - lo;
    late_cap = max(1, ceil((0.35 + 0.45 * (1 - progress)) * width));
    upper = min(hi, lo + late_cap);
    v = randi([lo, upper]);
end

function options = apply_default_options_v2(options)
    defaults = struct( ...
        'pf_max', 0.10, ...
        'pf_min', 0.05, ...
        'pf_progress_weight', 0.03, ...
        'pf_stagnation_weight', 0.08, ...
        'num_neighbor_pairs', 1, ...
        'max_archive_size', 100, ...
        'max_nfe', inf, ...
        'max_consecutive_zero_nfe_iterations', 100, ...
        'stagnation_window', 6, ...
        'stagnation_tol', 1e-6, ...
        'reproduction_activation_prob', 0.20, ...
        'dormancy_base_prob', 0.34, ...
        'dormancy_rank_weight', 0.24, ...
        'dormancy_stagnation_weight', 0.30, ...
        'dormancy_progress_weight', 0.10, ...
        'autotroph_base_prob', 0.34, ...
        'autotroph_progress_weight', 0.32, ...
        'autotroph_stagnation_weight', 0.28, ...
        'enable_decomposition_guidance', 'auto', ...
        'enable_directional_leader', 'auto', ...
        'enable_decomposition_neighbor_update', 'auto', ...
        'decomposition_auto_site_threshold', 16, ...
        'decomposition_neighbor_size', 8, ...
        'decomposition_max_neighbor_replacements', 2, ...
        'decomposition_accept_margin', 1e-4, ...
        'decomposition_neighbor_margin', 1e-4, ...
        'decomposition_leader_prob', 0.45, ...
        'decomposition_mix_min', 0.06, ...
        'decomposition_mix_max', 0.20, ...
        'enable_adaptive_sparse_weights', false, ...
        'adaptive_weight_update_interval', 10, ...
        'adaptive_weight_fraction', 0.20, ...
        'adaptive_weight_min_archive', 4, ...
        'large_decomposition_neighbor_size', 6, ...
        'large_decomposition_max_neighbor_replacements', 1, ...
        'large_decomposition_accept_margin', 5e-5, ...
        'large_decomposition_neighbor_margin', 5e-5, ...
        'large_decomposition_leader_prob', 0.32, ...
        'large_decomposition_mix_min', 0.04, ...
        'large_decomposition_mix_max', 0.14, ...
        'enable_large_scale_guidance', false, ...
        'large_scale_site_threshold', 16, ...
        'large_scale_elite_graft_prob', 0.24, ...
        'enable_mec_edge_intensification', false, ...
        'mec_edge_intensification_prob', 0.22, ...
        'enable_mec_backbone_intensification', false, ...
        'mec_backbone_intensification_prob', 0.08, ...
        'mec_backbone_core_fraction', 0.35, ...
        'mec_backbone_rows_per_site', 2, ...
        'mec_backbone_unit_fraction', 0.02, ...
        'mec_priority_service_count', 2, ...
        'mec_low_priority_trim_prob', 0.35, ...
        'enable_unchanged_skip', true, ...
        'enable_global_repair_cache', false, ...
        'enable_dormancy', true, ...
        'enable_reproduction', true, ...
        'enable_autotroph', true, ...
        'enable_heterotroph', true);

    names = fieldnames(defaults);
    for i = 1:numel(names)
        if ~isfield(options, names{i}) || isempty(options.(names{i}))
            options.(names{i}) = defaults.(names{i});
        end
    end
end

function options = resolve_dynamic_options_v2(options, nvars_size, lb, ub)
    options.adaptive_weight_update_interval = max(1, round(options.adaptive_weight_update_interval));
    options.adaptive_weight_fraction = min(0.80, max(0, options.adaptive_weight_fraction));
    options.adaptive_weight_min_archive = max(2, round(options.adaptive_weight_min_archive));
    is_mec_problem = is_mec_style_bounds(lb, ub);
    is_large_mec_problem = is_mec_problem && nvars_size(2) > options.large_scale_site_threshold;
    if is_auto_option(options.enable_decomposition_guidance)
        options.enable_decomposition_guidance = is_mec_problem;
    end
    if is_auto_option(options.enable_directional_leader)
        options.enable_directional_leader = options.enable_decomposition_guidance;
    end
    if is_auto_option(options.enable_decomposition_neighbor_update)
        options.enable_decomposition_neighbor_update = options.enable_decomposition_guidance;
    end
    options.enable_directional_leader = ...
        options.enable_decomposition_guidance && ...
        logical(options.enable_directional_leader);
    options.enable_decomposition_neighbor_update = ...
        options.enable_decomposition_guidance && ...
        logical(options.enable_decomposition_neighbor_update);
    if is_auto_option(options.enable_large_scale_guidance)
        options.enable_large_scale_guidance = is_large_mec_problem;
    end
    if is_auto_option(options.enable_mec_backbone_intensification)
        options.enable_mec_backbone_intensification = is_large_mec_problem;
    end
    if options.enable_decomposition_guidance && is_large_mec_problem
        options.decomposition_neighbor_size = min(options.decomposition_neighbor_size, ...
            options.large_decomposition_neighbor_size);
        options.decomposition_max_neighbor_replacements = min(options.decomposition_max_neighbor_replacements, ...
            options.large_decomposition_max_neighbor_replacements);
        options.decomposition_accept_margin = min(options.decomposition_accept_margin, ...
            options.large_decomposition_accept_margin);
        options.decomposition_neighbor_margin = min(options.decomposition_neighbor_margin, ...
            options.large_decomposition_neighbor_margin);
        options.decomposition_leader_prob = min(options.decomposition_leader_prob, ...
            options.large_decomposition_leader_prob);
        options.decomposition_mix_min = min(options.decomposition_mix_min, ...
            options.large_decomposition_mix_min);
        options.decomposition_mix_max = min(options.decomposition_mix_max, ...
            options.large_decomposition_mix_max);
    end
end

function tf = is_auto_option(value)
    tf = (ischar(value) && strcmpi(value, 'auto')) ...
        || (isstring(value) && isscalar(value) && strcmpi(char(value), 'auto'));
end
