"""Opening an append-only record stream, and naming its modes.

Every binary stream of the lab -- ``probes.bin``, ``forcing.bin`` and
the twin driver's -- is a flat sequence of fixed-size records beside a
``.json`` sidecar that says what they hold.  :func:`open_stream` is the
one judgement of whether a run may append to the pair it finds;
:func:`mode_harmonics` the wavenumbers a mode list denotes, which the
sidecars of the first two record.
"""

import json
import shlex
from collections.abc import Sequence
from pathlib import Path

from dnsjax.flows.registry import cartesian_systems
from dnsjax.harmonics import complex_harmonics, real_harmonics
from dnsjax.parameters import params
from dnsjax.sharding import sharding
from dnsjax.snapshot_meta import write_sidecar_json


def mode_harmonics(modes: Sequence[tuple[int, int]]) -> list[list[int]]:
    """The harmonics of the stored modes ``(i2, i3)``, one pair each.

    Axis-2 harmonics are *physical* wavenumbers: on the
    cylindrical/annular wedge the azimuthal mode of harmonic `$j$` is
    `$m = m_0 j$` (``geo.m0 = 1`` is the full circle), exactly as the
    geometry's ``Fourier.m`` builds it.  Cartesian axis 2 is `$k_z$`,
    which has no wedge factor.
    """
    m0 = 1 if params.phys.system in cartesian_systems else params.geo.m0
    q2 = complex_harmonics(params.res.nz) * m0
    q3 = real_harmonics(params.res.nx)
    return [[int(q2[i2]), int(q3[i3])] for i2, i3 in modes]


def cut_advice(bin_path: Path, n_records: int, record_size: int) -> str:
    """How to cut *bin_path* to its first *n_records*, for a refusal."""
    path = shlex.quote(str(bin_path.resolve()))
    return (
        f"Cut the file to its first {n_records} whole record(s), then "
        "resume again:\n"
        '  python3 -c "import os, sys; os.truncate(sys.argv[1], '
        f'{n_records * record_size})" {path}'
    )


def open_stream(
    bin_path: Path,
    json_path: Path,
    sidecar: dict,
    match_keys: Sequence[str],
    record_size: int,
    tag: str,
    n_resume: int | None = None,
) -> int:
    """Validate the stream to append to, or start it; its record count.

    An existing pair is appended to when its sidecar agrees with
    *sidecar* on *match_keys* and the ``.bin`` holds whole records of
    *record_size* bytes; anything else ends the run, the message
    opening with ``[tag]``.  The validation runs identically on every
    rank (shared filesystem, as for snapshots), so that a refusal ends
    all of them; only the main process writes the sidecar, atomically,
    since every rank tests its path first
    (:func:`~dnsjax.snapshot_meta.write_sidecar_json`).  *n_resume* is
    the number of records the resumed state has been through, where it
    fixes one: the cut advised for an incomplete record then keeps no
    more than those.
    """
    if bin_path.exists() and not json_path.exists():
        raise SystemExit(
            f"[{tag}] {bin_path} exists without its {json_path.name} "
            "sidecar; move it away."
        )
    if not json_path.exists():
        if sharding.main_device:
            write_sidecar_json(json_path, sidecar)
        return 0
    with open(json_path) as f:
        old = json.load(f)
    mismatch = [k for k in match_keys if old.get(k) != sidecar[k]]
    if mismatch:
        raise SystemExit(
            f"[{tag}] existing {json_path.name} does not match this run "
            f"(differs in: {', '.join(mismatch)}); move the old "
            f"{bin_path.name}/{json_path.name} pair away to start a "
            "fresh stream."
        )
    n_bytes = bin_path.stat().st_size if bin_path.exists() else 0
    n_records, rest = divmod(n_bytes, record_size)
    if rest:
        # The sidecar matched, so the record size is this run's, and a
        # run killed during an append leaves such a file.  Appending to
        # it would misplace every later record; cutting data is left to
        # the user, with the command that does it.
        keep = n_records if n_resume is None else min(n_records, n_resume)
        raise SystemExit(
            f"[{tag}] {bin_path} ends in an incomplete record ({rest} of "
            f"its {record_size} B), as a run killed while writing it "
            f"leaves it. {cut_advice(bin_path, keep, record_size)}"
        )
    sharding.print(f"[{tag}] appending to {bin_path} ({n_records} records).")
    return n_records
