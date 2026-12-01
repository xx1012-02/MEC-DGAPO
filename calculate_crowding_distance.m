function distance = calculate_crowding_distance(objectives)
%CALCULATE_CROWDING_DISTANCE Standard normalized NSGA-II crowding distance.

    [point_count, objective_count] = size(objectives);
    distance = zeros(point_count, 1);
    if point_count == 0
        return;
    end
    assert(all(isfinite(objectives), 'all'), ...
        'mec_dgapo:NonfiniteCrowdingObjective');

    for objective = 1:objective_count
        [sorted_values, order] = sort(objectives(:, objective));
        distance(order(1)) = Inf;
        distance(order(end)) = Inf;
        span = sorted_values(end) - sorted_values(1);
        if span > 0
            for i = 2:point_count - 1
                distance(order(i)) = distance(order(i)) + ...
                    (sorted_values(i + 1) - sorted_values(i - 1)) / span;
            end
        end
    end
end
