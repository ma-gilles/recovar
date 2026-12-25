"""RECOVAR: heterogeneity analysis for cryo-EM and cryo-ET."""

try:
    import recovar.jax_config  # noqa: F401
except ModuleNotFoundError:
    # Allow importing lightweight modules (e.g., utils and FFT helpers)
    # in environments where optional heavy dependencies are absent.
    pass

# With RECOVAR_PERF_REPORT_DIR set, report this process's peak memory at exit (after the JAX
# import above: see perf_tracking.install_exit_report).
from recovar.perf_tracking import install_exit_report as _install_exit_report

_install_exit_report()

try:
    from ._version import version as __version__
except ImportError:
    __version__ = "1.0.0b1"
