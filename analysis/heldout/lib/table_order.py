"""Row order of the tables that are grouped or sorted by method or by value.

The rows follow the text order of their keys, with kuDIRECT at the place where its upper-case part sorts: after DEtime
and before ImpulseDE2 (upper-case names sort before lower-case ones). The score tables, and the resampling loops that
follow the rows of a table, are written in this order. The value Order of onset and divergence sorts at the place
of its sort text in SORT_TEXT, between Divergence time and Onset time."""

SORT_TEXT = {"Order of onset and divergence": "Onset first or divergence first"}


def order_key(column):
    """the sort key of one key column: its text, kuDIRECT without the two lower-case letters, a value with a sort
    text at the place of that text"""
    if column.dtype != object:
        return column
    return column.map(lambda v: v[2:] if isinstance(v, str) and v.startswith("kuDIRECT") else SORT_TEXT.get(v, v))


def sort(frame, by, **kw):
    """frame.sort_values(by) in the row order of the tables"""
    return frame.sort_values(by, key=order_key, **kw)


def groups(frame, by, **kw):
    """frame.groupby(by) with the groups in the row order of the tables"""
    return sort(frame, by, kind="stable").groupby(by, sort=False, **kw)
