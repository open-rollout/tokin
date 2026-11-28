import json
import sys
from pathlib import Path

from hermes_cli.session_export import export_projection, to_legacy_export_dict
from persistence.conversation.messages import TranscriptRead, TranscriptView
from persistence_assembly import open_persistence, profile_scope

with open_persistence(profile_scope()) as store:
    if not store.usage.flush_usage():
        raise RuntimeError("Hermes usage did not finish persisting before export")
    sessions = [
        to_legacy_export_dict(session)
        for session in store.maintenance.export_all("oneshot", **export_projection(False))
    ]
    if not sessions:
        raise RuntimeError("Hermes has no oneshot session to export")
    sessions[0]["tokin_messages"] = [
        message.as_wire_row()
        for message in store.messages.read_transcript(
            sessions[0]["id"], TranscriptRead(view=TranscriptView.DISPLAY, include_lineage=True)
        )
    ]
    # The trial owns this profile; auxiliary usage spans compression ancestors and is counted once.
    auxiliary = store.usage_analytics.auxiliary_usage_by_model_task(started_after=0)
    sessions[0]["tokin_usage"] = {
        "input_tokens": sum(
            session["input_tokens"] + session["cache_read_tokens"] + session["cache_write_tokens"]
            for session in sessions
        )
        + sum(usage["input_tokens"] + usage["cache_read_tokens"] for usage in auxiliary),
        "output_tokens": sum(session["output_tokens"] for session in sessions)
        + sum(usage["output_tokens"] for usage in auxiliary),
    }

Path(sys.argv[1]).write_text("".join(json.dumps(session) + "\n" for session in sessions))
print(json.dumps({"id": sessions[0]["id"]}))
