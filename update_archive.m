function [archive, archive_vals] = update_archive(archive, archive_vals, population, pop_vals, max_archive_size)
    % archive: 现有的解 (cell 数组)
    % archive_vals: 现有解的目标值矩阵 (N x 2)
    % population: 当前种群的解 (cell 数组)
    % pop_vals: 当前种群的目标值 (M x 2)
    % max_archive_size: 存档的最大容量（例如 50）

    % 1. 合并当前存档和新种群
    combined_pop = [archive, population];
    combined_vals = [archive_vals; pop_vals];
    
    % 2. 找出合并后的非支配解
    is_dominated = false(1, size(combined_vals, 1));
    for i = 1:size(combined_vals, 1)
        for j = 1:size(combined_vals, 1)
            if i ~= j && dominates(combined_vals(j,:), combined_vals(i,:))
                is_dominated(i) = true;
                break;
            end
        end
    end
    
    % 提取非支配解
    archive = combined_pop(~is_dominated);
    archive_vals = combined_vals(~is_dominated, :);

    % Remove exact duplicate objective points so the archive size reflects
    % distinct Pareto trade-offs rather than repeated solutions.
    [archive_vals, unique_idx] = unique(archive_vals, 'rows', 'stable');
    archive = archive(unique_idx);
    
    % 3. 如果存档超限，进行“拥挤度剪枝”
    if size(archive_vals, 1) > max_archive_size
        % 计算拥挤距离 (Crowding Distance)
        dist = calculate_crowding_distance(archive_vals);
        % 按照距离从大到小排序，保留前 max_archive_size 个
        [~, idx] = sort(dist, 'descend');
        keep_idx = idx(1:max_archive_size);
        
        archive = archive(keep_idx);
        archive_vals = archive_vals(keep_idx, :);
    end
end
