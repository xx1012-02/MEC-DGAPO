function d = dominates(obj_vec1, obj_vec2)
    % obj_vec1: [目标1, 目标2] (例如 [-利润, 延迟])
    % d = true 表示 vec1 优于 vec2 (支配 vec2)
    
    % 在多目标中，我们要找所有目标都不比对方差，且至少有一个目标更好的方案
    % 因为我们统一转化为“越小越好”，所以用 <= 和 <
    d = all(obj_vec1 <= obj_vec2) && any(obj_vec1 < obj_vec2);
end