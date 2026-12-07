"""Summary of an effect modification result in the format of the tables individual_second_order.tsv and
joint_second_order_by_layer.tsv (the timing and size counts read from peak_time_call and size_changed_call).
Imported by format_effect_modification_summaries.py and check_atlas_identity.py."""
import numpy as np


def second_order_summary(r):
    s = r.difference_changed_call == "difference changed"
    w = r.widens_without_receptor[s].astype(float)
    t, z = _tim(r), _size(r)
    return dict(difference_changed=int(s.sum()), difference_changed_share=round(float(s.mean()), 4),
                widens_share=round(float(w.mean()), 3) if s.any() else np.nan,
                first_changed_difference_time_median=float(np.nanmedian(r.first_changed_difference_time[s])) if s.any() else np.nan,
                # Timing counts: the peak time changed inside the interaction screen.
                profile_changed=int(t.sum()), profile_changed_and_difference_changed=int((t & s).sum()),
                size_changed_call=int(z.sum()),
                interaction_any=int((t | z).sum()),
                profile_changed_diag=int(r.profile_changed.sum()) if "profile_changed" in r else np.nan)


def _tim(r):
    """Peak time changed (peak_time_call "peak later" or "peak earlier") inside the interaction screen."""
    return (r.peak_time_call.astype(str).isin(["peak later", "peak earlier"])
            & (r.difference_changed_call == "difference changed"))


def _size(r):
    """Size changed (size_changed_call "size changed")."""
    return (r.size_changed_call == "size changed").to_numpy()
