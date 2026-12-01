function d = dominates(obj_vec1, obj_vec2)
    % Pareto dominance for minimization objectives.
    d = all(obj_vec1 <= obj_vec2) && any(obj_vec1 < obj_vec2);
end
