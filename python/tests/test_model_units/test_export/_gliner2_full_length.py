# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Full-length GLiNER2.5-Decide requests and the ``gliner2`` package's outputs for them.

Each request is a long text with several tasks, cut at a word boundary so that its row is exactly
the 512-token position limit (the longest function) with no words dropped. A full row is where
float16 attention scores and DeBERTa's relative position terms are largest: the label markers sit
near the start of the row and the text runs to its end. Every request has a multi-label task.

Recorded with the ``gliner2`` package (2.2.0, CPU, float32) for ``fastino/GLiNER2.5-Decide`` at
``RECORDED_REVISION``: text, tasks, CRC-32 of the little-endian int32 ids, each task's label
logits, and the labels the package selected.
"""

from __future__ import annotations

import struct
import zlib
from collections.abc import Callable
from pathlib import Path

import pytest
import torch

from coreai_models.decision.gliner2 import (
    GLINER2_5_DECIDE,
    decide,
    encode_request,
    load_tokenizer,
    marker_ids,
    probabilities,
)
from tests.test_model_units.test_export._decision_host import parse_tasks

RECORDED_REVISION = "9d1bfb848cd16d93ee56ccbc59cd92bf0f284d90"
FULL_LENGTH_TOKENS = 512
ACTIVATION = {"single_label": "softmax", "multi_label": "sigmoid"}
DEFAULT_THRESHOLD = 0.5

FULL_LENGTH = [
    (
        (
            "Subject: Third outage this month on the order sync, need a call today\n\nHello, I "
            "manage store operations for a regional grocery chain with forty-one locations, and I "
            "am writing because the order sync between your platform and our warehouse system "
            "failed again last night. This is the third time since the first of the month. Around "
            "1:40 in the morning the nightly job stopped pushing purchase orders, and nobody on "
            "our side noticed until the produce trucks arrived at six with half of the expected "
            "pallets. Our receiving teams had to rebuild the orders by hand from the supplier "
            "invoices, which took most of the morning and left two stores without fresh bread and "
            "dairy until the afternoon. Your status page showed everything as operational the "
            "whole time, which is part of why I am frustrated. After the second failure your "
            "support agent told us the cause was an expired certificate on a partner endpoint and "
            "that monitoring had been added so it would not happen again. We were also promised a "
            "credit on the October invoice, but the invoice we received on Monday is for the full "
            "amount, and the late fee from September is still on it even though that was waived "
            "in writing. I would like three things. First, an engineer who can join a call with "
            "our integration lead today and explain what failed last night and why the monitoring "
            "did not catch it. Second, a corrected invoice that reflects the credit and removes "
            "the late fee. Third, a written plan for alerting us directly when the sync stops, "
            "because we cannot keep discovering outages from the loading dock. If the order sync "
            "fails again before the end of the quarter,"
        ),
        {
            "intent": {
                "labels": {
                    "incident_report": (
                        "The customer reports that a service failed or stopped working"
                    ),
                    "billing_dispute": "The customer disputes an invoice, credit or fee",
                    "feature_request": "The customer asks for new functionality",
                    "cancellation": "The customer wants to end the contract now",
                    "how_to_question": "The customer asks how to use the product",
                    "account_access": "The customer cannot sign in or manage users",
                }
            },
            "priority": ["p1", "p2", "p3", "p4"],
            "teams": {
                "labels": [
                    "integrations",
                    "billing",
                    "site_reliability",
                    "account_management",
                    "legal",
                    "sales",
                    "security",
                    "documentation",
                ],
                "multi_label": True,
                "cls_threshold": 0.4,
            },
            "churn_risk": {
                "labels": ["yes", "no"],
                "prompt": "Is the customer considering leaving for another vendor?",
            },
            "sentiment": ["positive", "negative", "neutral", "mixed"],
        },
        2122145663,
        [
            [1.14806, 1.60675, -3.5333, -4.72921, -3.35114, -3.88791],
            [-1.20492, -1.29805, -1.08799, -0.98741],
            [2.76851, 0.22689, -0.89628, -3.04507, -5.24656, -3.88184, -4.06407, -1.27394],
            [-0.14809, 0.19619],
            [-1.5043, -0.5839, -1.40511, -1.08955],
        ],
        [["billing_dispute"], ["p4"], ["integrations", "billing"], ["no"], ["negative"]],
    ),
    (
        (
            "I stayed four nights at this hotel for a conference and came away with mixed "
            "feelings. The location is hard to beat: the convention center is a seven minute "
            "walk, there is a subway entrance on the corner, and the neighborhood has good coffee "
            "and a late-night noodle place that saved me more than once. Check-in was slow. There "
            "were two people at the desk and a line of about fifteen guests, and it took forty "
            "minutes to get a key. The room itself was clean and the bed was excellent, firm "
            "without being hard, with good pillows, but the bathroom fan rattled and the shower "
            "took several minutes to get warm every morning. The air conditioning worked well and "
            "was quiet, which mattered because the street outside is busy until midnight and the "
            "windows do not block much noise. Housekeeping was inconsistent. On two days the room "
            "was made up by noon, on one day nobody came at all, and on the last day they took "
            "the towels and did not replace them. The wifi was fast enough for video calls in the "
            "room but dropped constantly in the lobby and the meeting rooms on the second floor, "
            "which was a problem because our team had booked one of them for a workshop. "
            "Breakfast was included in my rate and was better than I expected, with fresh fruit, "
            "eggs made to order and decent coffee, although it was crowded after eight. The gym "
            "was small, two treadmills and a rack of dumbbells, and one treadmill was out of "
            "order the entire week. Staff at the restaurant and the bar were friendly and "
            "remembered my name by the second evening. Prices for drinks were high even for the "
            "area. When I checked out, I found a parking charge on my bill even though I did not "
            "bring a car, and the front desk removed it after some back and forth. Overall I "
            "would stay here again for an event at the convention center, but I would not"
        ),
        {
            "aspects_positive": {
                "labels": [
                    "location",
                    "check_in",
                    "room_cleanliness",
                    "bed",
                    "bathroom",
                    "air_conditioning",
                    "noise",
                    "housekeeping",
                    "wifi",
                    "breakfast",
                    "gym",
                    "staff",
                    "price",
                    "billing",
                ],
                "multi_label": True,
                "cls_threshold": 0.5,
            },
            "aspects_negative": {
                "labels": [
                    "location",
                    "check_in",
                    "room_cleanliness",
                    "bed",
                    "bathroom",
                    "air_conditioning",
                    "noise",
                    "housekeeping",
                    "wifi",
                    "breakfast",
                    "gym",
                    "staff",
                    "price",
                    "billing",
                ],
                "multi_label": True,
                "cls_threshold": 0.5,
            },
            "overall": ["positive", "negative", "mixed", "neutral"],
            "rating": ["1", "2", "3", "4", "5"],
            "trip_type": ["business", "vacation", "family", "unknown"],
        },
        882225195,
        [
            [
                2.34236,
                -1.17613,
                0.89675,
                1.79305,
                -1.99465,
                3.12004,
                -3.31563,
                -1.42791,
                0.20121,
                1.05219,
                -0.94661,
                0.34058,
                -2.34522,
                -1.51128,
            ],
            [
                -2.38053,
                2.03675,
                -0.68025,
                -1.37414,
                1.5798,
                -1.68267,
                0.13304,
                2.7569,
                1.78132,
                -0.03105,
                0.90267,
                -0.34478,
                0.68616,
                0.6866,
            ],
            [-3.41669, -2.41303, 1.86675, -5.12475],
            [-1.91815, -1.4891, -1.58517, -1.36235, -1.43975],
            [0.42734, -1.23928, -2.99494, -1.69788],
        ],
        [
            [
                "location",
                "room_cleanliness",
                "bed",
                "air_conditioning",
                "wifi",
                "breakfast",
                "staff",
            ],
            ["check_in", "bathroom", "noise", "housekeeping", "wifi", "gym", "price", "billing"],
            ["mixed"],
            ["4"],
            ["business"],
        ],
    ),
    (
        (
            "City council meeting notes, Tuesday evening session. The council opened with public "
            "comment, which ran for almost an hour and focused on the proposed bus route changes "
            "in the eastern districts. Several residents said the removal of the Line 9 stop near "
            "the senior center would leave older riders with a long walk along a road without "
            "sidewalks, and a teacher from the middle school asked that the morning frequency be "
            "kept at fifteen minutes during the school year. The transit director said the "
            "changes were meant to shorten end-to-end trip times and that a shuttle could serve "
            "the senior center on weekdays, but she agreed to bring back a revised map before the "
            "vote next month. The council then heard the quarterly budget report. Sales tax "
            "revenue is running about four percent above the forecast, while permit fees are "
            "below it because two large housing projects were delayed. The finance officer "
            "recommended holding the surplus in reserve until the pension contribution for next "
            "year is known. A motion to fund two additional building inspectors from the surplus "
            "failed four to three. Next came a presentation from the water utility on the main "
            "replacement program. Crews replaced six miles of pipe this year, slightly behind "
            "schedule because of a supplier delay on valves, and the utility expects to catch up "
            "by spring. Council members asked about the boil-water notice in October; the utility "
            "said a pressure drop during a break triggered it and that residents were notified by "
            "text within ninety minutes. The parks department reported that the new splash pad "
            "will open in June and that the community garden waiting list has grown to more than "
            "two hundred households. The council approved, unanimously, a lease extension for the "
            "youth soccer league at the river fields and a small grant for the library's evening "
            "tutoring program. Under new business, one member asked staff to study a pilot for "
            "protected bike lanes downtown, with a report due in ninety days. The meeting "
            "adjourned shortly before eleven, and the next regular session is scheduled for the "
            "second Tuesday of next month at the same time in council chambers. Staff will post "
            "the revised bus map, the inspector staffing memo and the water utility's catch-up "
            "schedule to the city website at least one week before that session, and written "
            "comments on the route changes can be sent to the city clerk until the Friday before "
            "the vote. Residents who need an interpreter or a ride to the"
        ),
        {
            "topics": {
                "labels": [
                    "transit",
                    "budget",
                    "water",
                    "parks",
                    "housing",
                    "public_safety",
                    "education",
                    "cycling",
                ],
                "multi_label": True,
                "cls_threshold": 0.5,
            },
            "document_type": [
                "meeting_minutes",
                "news_article",
                "press_release",
                "email",
                "legal_filing",
                "opinion",
            ],
        },
        2699037252,
        [
            [5.40156, 3.00839, 2.99806, 2.93581, 0.18436, 0.03198, 1.42398, 1.4924],
            [2.53671, -3.73235, -4.44531, -4.55432, -4.62545, -4.85541],
        ],
        [
            [
                "transit",
                "budget",
                "water",
                "parks",
                "housing",
                "public_safety",
                "education",
                "cycling",
            ],
            ["meeting_minutes"],
        ],
    ),
]


def cached_snapshot() -> Path:
    """The cached snapshot at ``RECORDED_REVISION``; skips when it is not in the local cache."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        path = snapshot_download(
            GLINER2_5_DECIDE.hf_model_id,
            revision=RECORDED_REVISION,
            allow_patterns=["*.json", "*.safetensors"],
            local_files_only=True,
        )
    except LocalEntryNotFoundError:
        pytest.skip(f"fastino/GLiNER2.5-Decide@{RECORDED_REVISION} is not in the local cache")
    if not any(Path(path).glob("*.safetensors")):
        pytest.skip("the cached fastino/GLiNER2.5-Decide snapshot has no weights")
    return Path(path)


def check_full_length(
    model: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    snapshot: Path,
    tolerance: float,
) -> float:
    """Run ``FULL_LENGTH`` through ``model`` and compare with the recorded outputs.

    ``model`` takes ``(input_ids, attention_mask, label_positions)`` int32 and returns logits
    ``[1, K]``. Each row must encode to the recorded 512 ids; the logits must be finite, each
    task's top label and selected labels must equal the package's, and every probability must be
    within ``tolerance`` of the package's. Returns the largest probability difference.
    """
    tokenizer = load_tokenizer(snapshot)
    markers = marker_ids(tokenizer)

    def tokenize(piece: str) -> list[int]:
        return tokenizer(piece, add_special_tokens=False)["input_ids"]

    worst = 0.0
    for text, spec, crc, logits, selected in FULL_LENGTH:
        tasks = parse_tasks(spec)
        request = encode_request(tokenize, markers, text, tasks, FULL_LENGTH_TOKENS)
        ids = request.input_ids
        assert request.dropped_words == 0
        assert (len(ids), zlib.crc32(struct.pack(f"<{len(ids)}i", *ids))) == (
            FULL_LENGTH_TOKENS,
            crc,
        )
        with torch.no_grad():
            got = model(
                torch.tensor([ids], dtype=torch.int32),
                torch.ones(1, len(ids), dtype=torch.int32),
                torch.tensor([request.label_positions], dtype=torch.int32),
            )[0]
        assert got.dtype == torch.float32
        assert torch.isfinite(got).all(), f"non-finite logits for {text[:40]!r}"
        want = probabilities([v for task in logits for v in task], tasks, ACTIVATION)
        probs = probabilities(got.tolist(), tasks, ACTIVATION)
        for task, p, w, chosen in zip(tasks, probs, want, selected, strict=True):
            assert max(range(len(p)), key=p.__getitem__) == max(range(len(w)), key=w.__getitem__)
            assert decide(task, p, DEFAULT_THRESHOLD) == chosen, task.name
            diff = max(abs(a - b) for a, b in zip(p, w, strict=True))
            assert diff <= tolerance, f"{task.name}: max |dp| {diff:.2e} > {tolerance:.0e}"
            worst = max(worst, diff)
    return worst
