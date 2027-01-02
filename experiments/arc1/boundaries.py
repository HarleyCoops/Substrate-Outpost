"""Inspect the probability of beginning a visible message or tool call."""

import argparse
import json
import math
import struct
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common import check
from observe import checked, frames

MESSAGE, TOOL = 128004, 128006


def summarize(path, meta):
    """Start at the last prompt position. Count generated tokens from one."""
    check(meta["trigger"] == "all-predictions", "full observations required")
    (session,) = meta["sessions"]
    first = meta["window"]["start"]
    n = session["generated"]
    check(n > 0 and first + n == session["end"], "misaligned window")
    check(sys.byteorder == "little" and struct.calcsize("f") == 4, "need little-endian FP32")
    best = {}
    first_message = first_tool = None
    seen = 0
    pred = None
    for kind, slot, pos, _, raw in frames(path, lambda k, *_: k in (2, 4)):
        check(slot == session["slot"] and pos == first + seen < first + n, "misaligned frame")
        # cuda/observe.hpp writes a prediction followed by its vocabulary.
        if kind == 2:
            check(pred is None, "duplicate prediction")
            pred = json.loads(raw)
            continue
        check(pred is not None, "missing prediction")
        i = seen + 1
        winner = pred["selected"]
        values = memoryview(raw).cast("f")
        check(0 <= winner < len(values) and values[winner] == max(values), "non-greedy token")
        peak, message, tool = values[winner], values[MESSAGE], values[TOOL]
        check(math.isfinite(pred["logp"]) and pred["logp"] <= 0, "invalid log probability")
        for key, value in (("message", message), ("tool", tool)):
            # The daemon uses greedy decoding. Recover log p(tag) by subtracting
            # the logit gap from log p(winner), even outside its saved top six.
            gap = peak - value
            prob = math.exp(pred["logp"] - gap)
            if key not in best or prob > best[key]["probability"]:
                best[key] = dict(token=i, probability=prob, logit_gap=gap)
        if winner == MESSAGE and first_message is None:
            first_message = i
        if winner == TOOL and first_tool is None:
            first_tool = i
        seen += 1
        pred = None
    check(seen == n and pred is None, "incomplete vocabulary coverage")
    return dict(
        samples=n, stop=session["stop"], unframed_prefix=session["unframed_prefix_tokens"],
        first_message_token=first_message, first_tool_token=first_tool, best=best,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="full batch.obs with manifest and routes")
    path = parser.parse_args().file
    print(json.dumps(summarize(path, checked(path)), indent=2, allow_nan=False))
