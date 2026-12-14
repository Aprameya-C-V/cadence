"""Local, offline travel-reservation sandbox.

``Booking`` is a deterministic dialogue state machine backed by SQLite.  It
parses a destination, a day of week and a passenger count from typed or
spoken-style English, reads the draft back, and writes a row only after the
caller has heard the *current* full readback and then explicitly confirms.  No
network, no flight inventory, no external side effects: the only durable
effect is one row per confirmed booking in a local SQLite file.

Public API (exact)::

    Booking(db_path=":memory:", session_id="default", fault=False, lexicon=False)
    .handle(text: str, risk: bool = False) -> str
    .state() -> dict
    .ack() -> bool
    .interrupt() -> None
    .close() -> None

``state()`` keys::

    status       "collecting" | "reviewing" | "ready" | "confirmed" | "cancelled"
    version      monotonic draft version; any detail change bumps it
    destination  canonical city name or None
    day          "Monday" ... "Sunday" or None
    passengers   int or None
    count        committed rows for this session, counted in the database
    recovered    True when a stored session was restored or a timeout after a
                 commit was reconciled by key
    disclosed    True when the full readback for the current version was played

Status lifecycle::

    collecting  -> details missing
    reviewing   -> full readback played, not acknowledged yet
    ready       -> readback acknowledged, explicit confirm still required
    confirmed   -> one row committed (idempotent per session/version/key)
    cancelled   -> draft abandoned before any commit

The optional ``lexicon`` flag adds the closed-vocabulary phonetic destination
matcher from :mod:`cadence.lexicon` behind the alias tables. It only fills a
destination the aliases missed. The runtime enables it for the browser lab; the
default here stays off so the baseline stays reproducible. A wrong match remains
possible on corrupted transcripts, so the spoken readback is still the only
defence and is not bypassed.

Commit gate: details complete, ``disclosed`` for the current version, ``ack()``
for the current version, then an explicit confirm utterance.  Correcting a
detail bumps ``version`` and invalidates the acknowledgement, so the new
readback must be played and acknowledged again.  ``interrupt()`` clears the
acknowledgement, so a following confirm only repeats the readback.  Replaying
the readback ("repeat") opens a fresh acknowledgement window as well.  Risky
input (``risk=True``) never applies fields and never commits: it asks for the
destination and seat count to be restated, and confirmations are refused until
that restatement arrives.  A repeated confirm on a confirmed session writes
nothing, including after a reconnect, because the row key is derived from the
session, the version and the details.

Exact reply strings (short, spoken-friendly, no em dashes)::

    missing       "I still need the day." / "... the destination and the day."
    readback      "{n} seats to {city} on {day}. Say confirm, or tell me
                   what to change."
    risky         "Please repeat the destination and the seat count before
                   anything is booked."
    restate again "I still need the destination and the seat count repeated."
    committed     "Booked {n} seats to {city} on {day}. Reference {ref}."
    duplicate     "That booking is already confirmed. Nothing changed."
    timeout found "The connection timed out, but {n} seats to {city} on {day}
                   are booked."
    timeout lost  "The connection timed out and nothing was booked. Say
                   confirm to try again."
    confirmed     "Already booked: {n} seats to {city} on {day}."
    cancelled     "Cancelled. Nothing was booked."
    bad count     "I can book between 1 and 99 seats."
    unclear       "Sorry, I did not catch that. " plus the current prompt
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from datetime import datetime, timezone

from cadence.lexicon import match as lexicon_match

__all__ = [
    "Booking",
    "DAY_NAMES",
    "DESTINATIONS",
    "MAX_PASSENGERS",
    "MIN_PASSENGERS",
    "parse_details",
]

MIN_PASSENGERS = 1
MAX_PASSENGERS = 99
DAY_NAMES = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
DESTINATIONS = (
    "Ahmedabad",
    "Bengaluru",
    "Chennai",
    "Delhi",
    "Goa",
    "Hyderabad",
    "Jaipur",
    "Kochi",
    "Kolkata",
    "Lucknow",
    "Mumbai",
    "Pune",
)

CITY_CODES = {
    "delta echo lima": "Delhi",
    "bravo oscar mike": "Mumbai",
    "golf oscar india": "Goa",
    "mike alpha alpha": "Chennai",
    "hotel yankee delta": "Hyderabad",
    "papa november quebec": "Pune",
}
_DEST_ALIASES = {
    "ahmedabad": "Ahmedabad",
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "calcutta": "Kolkata",
    "chennai": "Chennai",
    "cochin": "Kochi",
    "delhi": "Delhi",
    "goa": "Goa",
    "hyderabad": "Hyderabad",
    "jaipur": "Jaipur",
    "kochi": "Kochi",
    "kolkata": "Kolkata",
    "lucknow": "Lucknow",
    "madras": "Chennai",
    "mumbai": "Mumbai",
    "new delhi": "Delhi",
    "pune": "Pune",
}

_DAY_ALIASES = {
    "mon": "Monday",
    "monday": "Monday",
    "tue": "Tuesday",
    "tues": "Tuesday",
    "tuesday": "Tuesday",
    "wed": "Wednesday",
    "wednesday": "Wednesday",
    "thu": "Thursday",
    "thur": "Thursday",
    "thurs": "Thursday",
    "thursday": "Thursday",
    "fri": "Friday",
    "friday": "Friday",
    "sat": "Saturday",
    "saturday": "Saturday",
    "sun": "Sunday",
    "sunday": "Sunday",
}

_UNITS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_CONFIRM = frozenset(
    {
        "confirm",
        "confirmed",
        "yes confirm",
        "ok confirm",
        "okay confirm",
        "please confirm",
        "i confirm",
        "book it",
        "go ahead",
    }
)
_CANCEL = frozenset(
    {"cancel", "cancel that", "abort", "stop", "never mind", "nevermind"}
)
_REPEAT = frozenset(
    {"repeat", "repeat please", "say again", "read it back", "read that back"}
)
# Any of these inside a confirmation means the caller is not simply agreeing.
_RETRACT = frozenset(
    {
        "no",
        "wait",
        "stop",
        "cancel",
        "never",
        "nope",
        "actually",
        "change",
        "but",
        "hold",
        "rewind",
    }
)

_TOKEN_RE = re.compile(r"[a-z]+|\d+")
_PUNCT_RE = re.compile(r"[^a-z0-9 ]+")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS booking_session (
    session_id        TEXT PRIMARY KEY,
    version           INTEGER NOT NULL,
    destination       TEXT,
    day               TEXT,
    passengers        INTEGER,
    ack_version       INTEGER NOT NULL,
    disclosed_version INTEGER NOT NULL,
    status            TEXT NOT NULL,
    challenge INTEGER NOT NULL DEFAULT 0,
    risk_pending INTEGER NOT NULL DEFAULT 0,
    echo_needed INTEGER NOT NULL DEFAULT 0,
    destination_confidence REAL,
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reservation (
    reservation_key TEXT PRIMARY KEY,
    session_id      TEXT NOT NULL,
    destination     TEXT NOT NULL,
    day             TEXT NOT NULL,
    passengers      INTEGER NOT NULL,
    version         INTEGER NOT NULL,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS reservation_session ON reservation(session_id);
"""


class _InjectedTimeout(RuntimeError):
    """Simulated transport failure raised immediately after a commit."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _normalize(text: str) -> str:
    return " ".join(_PUNCT_RE.sub(" ", text.lower()).split())


def _parse_count(tokens: list[str]) -> int | None:
    for index, token in enumerate(tokens):
        if token.isdigit():
            return int(token)
        if token in _TENS:
            base = _TENS[token]
            nxt = tokens[index + 1] if index + 1 < len(tokens) else ""
            if nxt in _UNITS and _UNITS[nxt] < 10:
                return base + _UNITS[nxt]
            return base
        if token in _UNITS:
            return _UNITS[token]
    return None


_COUNT_HOMOPHONES = {"too": "two", "ate": "eight", "eighth": "eight"}


def _parse(text: str, lexicon: bool = False) -> dict[str, object]:
    """Extract whatever booking details the utterance carries.

    The optional lexicon flag adds the closed-vocabulary phonetic slot matcher
    from cadence.lexicon. It only fills a destination the alias tables missed, so
    the default behaviour is unchanged.
    """
    tokens = _TOKEN_RE.findall(_normalize(text))
    fields: dict[str, object] = {}
    if text in CITY_CODES:
        return {"destination": CITY_CODES[text]}

    for index in range(len(tokens) - 1):
        pair = f"{tokens[index]} {tokens[index + 1]}"
        if pair in _DEST_ALIASES:
            fields["destination"] = _DEST_ALIASES[pair]
            break
    if "destination" not in fields:
        for token in tokens:
            if token in _DEST_ALIASES:
                fields["destination"] = _DEST_ALIASES[token]
                break
    if "destination" not in fields and lexicon:
        spotted = lexicon_match(text)
        if spotted is not None:
            fields["destination"] = spotted.destination
            fields["destination_confidence"] = spotted.score

    for token in tokens:
        if token in _DAY_ALIASES:
            fields["day"] = _DAY_ALIASES[token]
            break

    # The recogniser writes these for a count; only directly before "seats".
    heard = [
        _COUNT_HOMOPHONES.get(token, token) if after in ("seat", "seats") else token
        for token, after in zip(tokens, [*tokens[1:], ""], strict=True)
    ]
    count = _parse_count(heard)
    if count is not None:
        fields["passengers"] = count
    return fields


def parse_details(text: str, lexicon: bool = False) -> dict[str, object]:
    """Expose the slot parser for benchmarks, without touching a session."""
    return _parse(text, lexicon)


def _join(labels: list[str]) -> str:
    if len(labels) <= 1:
        return "".join(labels)
    return ", ".join(labels[:-1]) + " and " + labels[-1]


class Booking:
    """Offline reservation sandbox with an idempotent SQLite commit path."""

    def __init__(
        self,
        db_path: str = ":memory:",
        session_id: str = "default",
        fault: bool = False,
        lexicon: bool = False,
        echo: bool = False,
    ) -> None:
        if not isinstance(db_path, str) or not db_path.strip():
            raise ValueError("db_path must be a non-empty str")
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty str")
        self._session = session_id.strip()
        self._fault = bool(fault)
        self._lexicon = bool(lexicon)
        # When a destination arrives through the phonetic matcher rather than an
        # exact alias, the caller is asked to repeat the city in the confirmation.
        self._echo = bool(echo)
        self._echo_needed = False
        self._echoed = False
        self._destination_confidence: float | None = None
        self._conn: sqlite3.Connection | None = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.executescript(_SCHEMA)
            columns = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(booking_session)")
            }
            for field, kind in (
                ("challenge", "INTEGER NOT NULL DEFAULT 0"),
                ("risk_pending", "INTEGER NOT NULL DEFAULT 0"),
                ("echo_needed", "INTEGER NOT NULL DEFAULT 0"),
                ("destination_confidence", "REAL"),
            ):
                if field not in columns:
                    self._conn.execute(
                        f"ALTER TABLE booking_session ADD COLUMN {field} {kind}"
                    )

        self._status = "collecting"
        self._version = 0
        self._destination: str | None = None
        self._day: str | None = None
        self._passengers: int | None = None
        self._ack_version = -1
        self._disclosed_version = -1
        self._risk_pending = False
        self._challenge = False
        self._interrupted = False
        self._recovered = False

        row = self._conn.execute(
            "SELECT * FROM booking_session WHERE session_id = ?", (self._session,)
        ).fetchone()
        if row is None:
            self._persist()
        else:
            self._version = int(row["version"])
            self._destination = row["destination"]
            self._day = row["day"]
            self._passengers = row["passengers"]
            self._ack_version = int(row["ack_version"])
            self._disclosed_version = int(row["disclosed_version"])
            self._status = str(row["status"])
            self._challenge = bool(row["challenge"])
            self._risk_pending = bool(row["risk_pending"])
            # A phonetic destination stays conditional across a reconnect: the
            # caller still has to restate it, because no echo is persisted.
            self._echo_needed = bool(row["echo_needed"])
            confidence = row["destination_confidence"]
            self._destination_confidence = (
                float(confidence) if isinstance(confidence, (int, float)) else None
            )
            self._recovered = True

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> Booking:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- state -------------------------------------------------------------

    def state(self) -> dict[str, object]:
        return {
            "status": self._status,
            "destination_confidence": self._destination_confidence,
            "echo_required": self._echo_needed and not self._echoed,
            "version": self._version,
            "destination": self._destination,
            "day": self._day,
            "passengers": self._passengers,
            "count": self._count(),
            "recovered": self._recovered,
            "disclosed": self._disclosed_version == self._version,
        }

    def _count(self) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS n FROM reservation WHERE session_id = ?",
            (self._session,),
        ).fetchone()
        return int(row["n"])

    def _persist(self) -> None:
        now = _now()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO booking_session (
                    session_id, version, destination, day, passengers,
                    ack_version, disclosed_version, status, challenge, risk_pending,
                    echo_needed, destination_confidence, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    version = excluded.version,
                    destination = excluded.destination,
                    day = excluded.day,
                    passengers = excluded.passengers,
                    ack_version = excluded.ack_version,
                    disclosed_version = excluded.disclosed_version,
                    status = excluded.status,
                    challenge=excluded.challenge, risk_pending=excluded.risk_pending,
                    echo_needed=excluded.echo_needed,
                    destination_confidence=excluded.destination_confidence,
                    updated_at = excluded.updated_at
                """,
                (
                    self._session,
                    self._version,
                    self._destination,
                    self._day,
                    self._passengers,
                    self._ack_version,
                    self._disclosed_version,
                    self._status,
                    int(self._challenge),
                    int(self._risk_pending),
                    int(self._echo_needed),
                    self._destination_confidence,
                    now,
                    now,
                ),
            )

    # -- acknowledgement ---------------------------------------------------

    def ack(self) -> bool:
        """Accept the last full readback. False when it is stale or missing.

        A receipt starts a fresh authorization window, so any restatement that
        arrived before the caller had heard the readback no longer counts.
        """
        if self._status in ("confirmed", "cancelled") or not self._complete():
            return False
        if self._risk_pending or self._disclosed_version != self._version:
            return False
        self._ack_version = self._version
        self._echoed = False
        self._interrupted = False
        self._sync_status()
        self._persist()
        return True

    def interrupt(self) -> None:
        """Invalidate pending authorization; committed rows are untouched."""
        if self._status == "confirmed":
            return
        self._ack_version = -1
        self._disclosed_version = -1
        self._echoed = False
        self._interrupted = True
        self._sync_status()
        self._persist()

    # -- dialogue ----------------------------------------------------------

    def handle(self, text: str, risk: bool = False) -> str:
        if not isinstance(text, str):
            raise TypeError("text must be a str")
        utterance = _normalize(text)
        if not utterance:
            raise ValueError("text must not be empty")

        if risk and self._status != "confirmed":
            return self._risky_prompt()

        if self._status == "confirmed":
            return self._confirmed_echo()

        if utterance in _CANCEL:
            return self._cancel()

        if utterance in CITY_CODES:
            self._challenge = True
        if (
            self._challenge
            and self._complete()
            and (utterance.startswith("confirm ") or utterance in _CONFIRM)
        ):
            parts = utterance.split()
            if (
                parts[0] == "confirm"
                and len(parts) == 3
                and _parse_count([parts[1]]) == self._passengers
                and parts[2] == self._day.lower()
            ):
                return self._try_commit()
            return self._readback()
        if utterance in _REPEAT:
            return self._readback() if self._complete() else self._missing()

        if self._risk_pending:
            fields = _parse(utterance, self._lexicon)
            if "destination" not in fields or "passengers" not in fields:
                return "I still need the destination and the seat count repeated."
            self._risk_pending = False
            if utterance in _CONFIRM:
                return self._readback()
            return self._apply(fields)

        if self._status == "cancelled":
            fields = _parse(utterance, self._lexicon)
            if not fields:
                return "Cancelled. Nothing was booked."
            self._reset_draft()
            return self._apply(fields)

        if not self._challenge and self._complete() and utterance.startswith("confirm "):
            tokens = _TOKEN_RE.findall(utterance)
            if any(token in _RETRACT for token in tokens):
                # "confirm Delhi two no wait" is not a confirmation of the draft.
                self._echoed = False
                return self._readback()
            fields = _parse(utterance, self._lexicon)
            city = fields.get("destination")
            count = fields.get("passengers")
            day = fields.get("day")
            fields.pop("destination_confidence", None)
            if city is None:
                return self._echo_prompt()
            if city != self._destination:
                return self._apply(fields)
            mismatched: dict[str, object] = {}
            if count is not None and count != self._passengers:
                mismatched["passengers"] = count
            if day is not None and day != self._day:
                mismatched["day"] = day
            if mismatched:
                return self._apply(mismatched)
            if count is None:
                self._echoed = False
                return self._echo_prompt()
            self._echoed = True
            return self._try_commit()

        if utterance in _CONFIRM:
            if self._echo_needed and not self._echoed:
                return self._echo_prompt()
            return self._try_commit()

        fields = _parse(utterance, self._lexicon)
        if not fields:
            return f"Sorry, I did not catch that. {self._prompt()}"
        return self._apply(fields)

    # -- draft mutation ----------------------------------------------------

    def _reset_draft(self) -> None:
        self._destination = None
        self._day = None
        self._passengers = None
        self._version += 1
        self._ack_version = -1
        self._disclosed_version = -1
        self._interrupted = False
        self._status = "collecting"
        self._persist()

    def _apply(self, fields: dict[str, object]) -> str:
        passengers = fields.get("passengers")
        if passengers is not None and not (
            isinstance(passengers, int)
            and MIN_PASSENGERS <= passengers <= MAX_PASSENGERS
        ):
            return "I can book between 1 and 99 seats."

        changed = False
        for name in ("destination", "day", "passengers"):
            if name in fields and getattr(self, f"_{name}") != fields[name]:
                setattr(self, f"_{name}", fields[name])
                changed = True
                if name == "destination" and self._echo:
                    self._echoed = False
        if "destination" in fields:
            confidence = fields.get("destination_confidence")
            self._destination_confidence = (
                float(confidence) if isinstance(confidence, (int, float)) else None
            )
            # Exact aliases are trusted; a phonetic match asks for a city echo.
            self._echo_needed = self._echo and self._destination_confidence is not None

        if changed:
            self._version += 1
            self._ack_version = -1
            self._disclosed_version = -1
        self._sync_status()
        self._persist()

        if not self._complete():
            return self._missing()
        return self._readback() if changed else self._prompt()

    def _sync_status(self) -> None:
        if self._status in ("confirmed", "cancelled"):
            return
        if not self._complete():
            self._status = "collecting"
        elif (
            self._ack_version == self._version
            and self._disclosed_version == self._version
        ):
            self._status = "ready"
        else:
            self._status = "reviewing"

    # -- readback and prompts ---------------------------------------------

    def _complete(self) -> bool:
        return (
            self._destination is not None
            and self._day is not None
            and self._passengers is not None
        )

    def _missing_labels(self) -> list[str]:
        labels = []
        if self._destination is None:
            labels.append("destination")
        if self._day is None:
            labels.append("day")
        if self._passengers is None:
            labels.append("number of seats")
        return labels

    def _missing(self) -> str:
        if self._missing_labels() == ["destination"]:
            return "Which city? You can also spell the airport code using the phonetic alphabet."
        return f"I still need the {_join(self._missing_labels())}."

    def _prompt(self) -> str:
        return self._readback() if self._complete() else self._missing()

    def _readback(self) -> str:
        # A fresh readback always starts a new authorization window: the ack
        # that preceded it referred to an earlier rendition, not this one.
        self._ack_version = -1
        self._disclosed_version = self._version
        self._echoed = False
        self._sync_status()
        self._persist()
        if self._challenge:
            return f"{self._passengers} seats to {self._destination} on {self._day}. Say confirm followed by the seat count and weekday."
        if self._echo_needed and not self._echoed:
            return (
                f"{self._passengers} seats to {self._destination} on {self._day}. "
                "Say confirm, the city name and the seat count."
            )
        return (
            f"{self._passengers} seats to {self._destination} on {self._day}. "
            "Say confirm, or tell me what to change."
        )

    def _echo_prompt(self) -> str:
        return "Say confirm, the city name and the seat count."

    def _risky_prompt(self) -> str:
        self._risk_pending = True
        self._ack_version = -1
        self._sync_status()
        self._persist()
        return "Please repeat the destination and the seat count before anything is booked."

    def _cancel(self) -> str:
        self._challenge = False
        self._status = "cancelled"
        self._ack_version = -1
        self._disclosed_version = -1
        self._persist()
        return "Cancelled. Nothing was booked."

    def _confirmed_echo(self) -> str:
        return (
            f"Already booked: {self._passengers} seats to {self._destination} "
            f"on {self._day}."
        )

    # -- commit ------------------------------------------------------------

    def _key(self) -> str:
        raw = "|".join(
            (
                self._session,
                str(self._version),
                str(self._destination),
                str(self._day),
                str(self._passengers),
            )
        )
        return hashlib.blake2b(raw.encode(), digest_size=8).hexdigest()

    def _find(self, key: str) -> sqlite3.Row | None:
        return self._conn.execute(
            "SELECT * FROM reservation WHERE reservation_key = ?", (key,)
        ).fetchone()

    def _insert(self, key: str) -> bool:
        try:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO reservation (
                        reservation_key, session_id, destination, day,
                        passengers, version, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        key,
                        self._session,
                        self._destination,
                        self._day,
                        self._passengers,
                        self._version,
                        _now(),
                    ),
                )
            return True
        except sqlite3.IntegrityError:
            return False

    def _try_commit(self) -> str:
        if not self._complete():
            return self._missing()
        if (
            self._ack_version != self._version
            or self._disclosed_version != self._version
        ):
            return self._readback()
        if self._risk_pending or self._interrupted:
            return self._readback()
        if self._echo_needed and not self._echoed:
            return self._readback()

        key = self._key()
        if self._find(key) is not None:
            self._status = "confirmed"
            self._persist()
            return "That booking is already confirmed. Nothing changed."

        try:
            self._insert(key)
            if self._fault:
                raise _InjectedTimeout("simulated timeout after commit")
        except _InjectedTimeout:
            row = self._find(key)
            self._recovered = True
            if row is None:
                self._ack_version = -1
                self._sync_status()
                self._persist()
                return "The connection timed out and nothing was booked. Say confirm to try again."
            self._status = "confirmed"
            self._persist()
            return (
                f"The connection timed out, but {row['passengers']} seats to "
                f"{row['destination']} on {row['day']} are booked."
            )

        self._status = "confirmed"
        self._persist()
        reference = hashlib.blake2b(key.encode(), digest_size=4).hexdigest()
        return (
            f"Booked {self._passengers} seats to {self._destination} on "
            f"{self._day}. Reference {reference}."
        )
