function [archive, archive_vals] = update_archive(archive, archive_vals, population, pop_vals, max_archive_size)
    % Update the bounded nondominated archive.

    % Merge the archive and current population.
    combined_pop = [archive, population];
    combined_vals = [archive_vals; pop_vals];

    % Identify dominated solutions.
    is_dominated = false(1, size(combined_vals, 1));
    for i = 1:size(combined_vals, 1)
        for j = 1:size(combined_vals, 1)
            if i ~= j && dominates(combined_vals(j,:), combined_vals(i,:))
                is_dominated(i) = true;
                break;
            end
        end
    end

    % Retain nondominated solutions.
    archive = combined_pop(~is_dominated);
    archive_vals = combined_vals(~is_dominated, :);

    % Remove duplicate objective vectors.
    [archive_vals, unique_idx] = unique(archive_vals, 'rows', 'stable');
    archive = archive(unique_idx);

    % Truncate the archive using crowding distance.
    if size(archive_vals, 1) > max_archive_size
        dist = calculate_crowding_distance(archive_vals);
        [~, idx] = sort(dist, 'descend');
        keep_idx = idx(1:max_archive_size);

        archive = archive(keep_idx);
        archive_vals = archive_vals(keep_idx, :);
    end
end
