"""Versioned conservative presets; values are frozen into every run."""
V2_SETTINGS=dict(min_safe_seconds=300,start_guard_seconds=15,end_guard_seconds=30,respect_human_bounds=False)
FINAL_SETTINGS=dict(min_safe_seconds=600,start_guard_seconds=15,end_guard_seconds=30,respect_human_bounds=True)


def is_conservative(name):
    return name in ('conservative_v2','final_10min')


def settings_for(name):
    if name=='final_10min':return dict(FINAL_SETTINGS)
    if name=='conservative_v2':return dict(V2_SETTINGS)
    raise ValueError('not a conservative preset: '+str(name))
