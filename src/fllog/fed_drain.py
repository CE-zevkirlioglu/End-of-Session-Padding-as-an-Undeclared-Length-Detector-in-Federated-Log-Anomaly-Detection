"""Federated Drain: local parsing and a global event vocabulary built from keyed digests.

Protocol
  1. Every client runs a local Drain on its own training log (raw logs and template text stay local).
  2. Templates are canonicalised and turned into HMAC-SHA256 digests with a key shared by the clients.
  3. Clients send only their digest sets. The server merges them and assigns a sequential id to every digest
     (PAD = 0 and UNK = 1 are fixed).
  4. The server publishes the digest → id mapping.
  5. A client maps local template → digest → global id. A message that matches no template becomes UNK.

Reconciliation (a step added in this work)
  The generalisation of a local Drain depends on local data: a client that sees both "… terminating" and
  "… Interrupted." messages ends with the template "… <*>", while a client that sees only the first keeps
  "… terminating". The same message then gets different ids at the two clients.
  To remove this, every client also sends the digests of the forms of its template in which a single fixed
  word is replaced by a wildcard (neighbour forms). If a neighbour digest of a template equals the template
  digest of another client, the server links that template to the more general one. The server still sees
  only digests and the equalities between them.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from typing import Iterable, Optional, Sequence

from .parsing import FIRST_EVENT_ID, PAD_ID, UNK_ID, DrainParser

_MASK = re.compile(r"<[A-Za-z*]+>")
_RUN = re.compile(r"(?:<\*>\s*){2,}")
_WS = re.compile(r"\s+")
WILDCARD = "<*>"


def canonicalize(template: str) -> str:
    """Brings a template into a canonical form that does not depend on the client.

    Lower case; all masks (<NUM>, <IP>, <BLK> …) and the Drain wildcard are reduced to a single wildcard (<*>);
    consecutive wildcards collapse into one and repeated spaces into one space.
    """
    t = _MASK.sub(WILDCARD, template).lower()
    t = _WS.sub(" ", t).strip()
    t = _RUN.sub(WILDCARD + " ", t + " ").strip()
    return t


def digest(key: bytes, text: str) -> str:
    """Keyed digest (HMAC-SHA256, hexadecimal). A server that does not know the key cannot run a dictionary attack."""
    return hmac.new(key, text.encode("utf-8"), hashlib.sha256).hexdigest()


def neighbor_forms(canonical: str) -> list[str]:
    """Forms of the canonical template in which a single fixed word is replaced by a wildcard."""
    tokens = canonical.split(" ")
    out = []
    for i, tok in enumerate(tokens):
        if tok == WILDCARD:
            continue
        form = canonicalize(" ".join(tokens[:i] + [WILDCARD] + tokens[i + 1:]))
        if form != canonical and form not in out:
            out.append(form)
    return out


class ClientParser:
    """The local parser of one client and the digests it sends to the server."""

    def __init__(self, key: bytes, depth: int = 4, sim_th: float = 0.5, canonical: bool = True):
        self.key, self.canonical = key, canonical
        self.drain = DrainParser(depth=depth, sim_th=sim_th)
        self.template_digest: dict[int, str] = {}    # local event number → template digest
        self.neighbors: dict[str, list[str]] = {}    # template digest → neighbour form digests

    def _form(self, text: str) -> str:
        return canonicalize(text) if self.canonical else text

    def fit(self, messages: Iterable[str]) -> "ClientParser":
        """Trains the local Drain on the local training messages and prepares the digests."""
        self.drain.fit(messages)
        for local_id, template in self.drain.templates().items():
            form = self._form(template)
            d = digest(self.key, form)
            self.template_digest[local_id] = d
            self.neighbors[d] = [digest(self.key, f) for f in neighbor_forms(form)] if self.canonical else []
        return self

    def upload(self, with_neighbors: bool = True) -> dict:
        """Message to the server: digests only. It contains no template text and no raw log."""
        ds = sorted(set(self.template_digest.values()))
        return {"digests": ds, "neighbors": {d: self.neighbors[d] for d in ds} if with_neighbors else {}}

    def map_message(self, message: str, dictionary: dict[str, int], fallback: bool = True) -> int:
        """Maps a message to its global id.

        The local Drain template is tried first. If none matches and ``fallback`` is on, the digest of the
        canonical form of the message itself is looked up in the vocabulary (another client may have reported
        the same form as a template). If that also fails, UNK is returned.
        """
        local = self.drain.match(message)
        if local is not None:
            return dictionary.get(self.template_digest[local], UNK_ID)
        if fallback:
            return dictionary.get(digest(self.key, self._form(message)), UNK_ID)
        return UNK_ID


def build_dictionary(uploads: Sequence[dict], reconcile: bool = True) -> tuple[dict[str, int], dict]:
    """Server: merges the digest sets, reconciles them (optional) and assigns sequential ids.

    The returned dictionary maps EVERY template digest sent by the clients to a global id.
    In reconciliation the more specific template takes the id of the more general template whose neighbour digest matches.
    """
    all_digests = sorted(set(d for u in uploads for d in u["digests"]))
    known = set(all_digests)
    parent = {d: d for d in all_digests}
    n_links = 0
    if reconcile:
        for u in uploads:
            for d, neigh in u["neighbors"].items():
                targets = sorted(n for n in neigh if n in known and n != d)
                if targets and parent[d] == d:
                    parent[d] = targets[0]              # link to the more general form
                    n_links += 1

    def root(d: str) -> str:
        seen = set()
        while parent[d] != d and d not in seen:
            seen.add(d)
            d = parent[d]
        return d

    roots = sorted(set(root(d) for d in all_digests))
    root_id = {r: FIRST_EVENT_ID + i for i, r in enumerate(roots)}
    dictionary = {d: root_id[root(d)] for d in all_digests}
    stats = {
        "digest_count": len(all_digests), "id_count": len(roots), "vocab_size": len(roots) + 2,
        "reconciled_digests": n_links, "pad": PAD_ID, "unk": UNK_ID,
    }
    return dictionary, stats


def protocol_bytes(uploads: Sequence[dict], dictionary: dict[str, int], digest_bytes: int = 32, id_bytes: int = 2) -> dict:
    """One-off communication cost of the vocabulary setup (bytes)."""
    up = sum((len(u["digests"]) + sum(len(v) for v in u["neighbors"].values())) * digest_bytes for u in uploads)
    down = len(uploads) * len(dictionary) * (digest_bytes + id_bytes)
    return {"upload": up, "download": down, "total": up + down}


def message_level_map(claims: dict[str, list[int]]) -> dict[str, int]:
    """Message-level reconciliation.

    Local Drains can put the same message into templates of different generality ("sshd: <*> for <*> …" and
    "sshd: accepted publickey for <*> …"), which single-word neighbour forms cannot catch. In this step every
    client sends the keyed digest of the canonical form of every masked message it saw in training, together
    with the global id of the local template of that message (``claims``: message digest → ids proposed by the clients).
    For every message digest the server selects the most specific id: the id that collects the fewest distinct
    message digests (smaller id on ties). The same message then gets the same id at all clients and overly general
    local templates ("kernel: <*>") do not absorb other events. The server still sees only digests.
    """
    size: dict[int, int] = {}
    for ids in claims.values():
        for i in set(ids):
            size[i] = size.get(i, 0) + 1
    return {md: min(set(ids), key=lambda i: (size[i], i)) for md, ids in claims.items()}
