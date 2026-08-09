"""Small dependency-free helpers for temporal dataset construction."""


def causal_history_positions(frame_ids, current_position, num_history, stride=1):
    """Return positions for ``t-stride, ..., t-num_history*stride``.

    An empty list is returned when any requested frame is missing.  Calling
    this function per sequence makes crossing a sequence boundary impossible.
    """
    num_history = max(0, int(num_history))
    stride = max(1, int(stride))
    if num_history == 0:
        return []
    current_id = int(frame_ids[current_position])
    positions = []
    for history_index in range(1, num_history + 1):
        position = current_position - history_index * stride
        if position < 0:
            return []
        if current_id - int(frame_ids[position]) != history_index * stride:
            return []
        positions.append(position)
    return positions
