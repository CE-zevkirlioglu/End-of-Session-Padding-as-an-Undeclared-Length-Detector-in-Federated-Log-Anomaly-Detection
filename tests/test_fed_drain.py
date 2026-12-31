import re

from fllog.fed_drain import ClientParser, build_dictionary, canonicalize, digest, neighbor_forms, protocol_bytes
from fllog.parsing import FIRST_EVENT_ID, UNK_ID

KEY = b"key-shared-by-the-clients"
TERM = "PacketResponder <NUM> for block <BLK> terminating"
INTR = "PacketResponder <NUM> for block <BLK> Interrupted."
RECV = "Receiving block <BLK> src: <IP> dest: <IP>"
SIZE = "Received block <BLK> of size <NUM> from <IP>"


def test_canonicalisation():
    assert canonicalize("PacketResponder <NUM> for block <BLK>   terminating") == "packetresponder <*> for block <*> terminating"
    assert canonicalize("ciod: Error loading <*> <*> <PATH>") == "ciod: error loading <*>"          # consecutive wildcards become one wildcard
    assert canonicalize("A <*> <NUM> b <HEX>") == "a <*> b <*>"
    assert canonicalize(canonicalize(TERM)) == canonicalize(TERM)                                 # unchanged when applied again


def test_digest_depends_on_key_and_leaks_no_text():
    d = digest(KEY, canonicalize(TERM))
    assert re.fullmatch(r"[0-9a-f]{64}", d)
    assert d == digest(KEY, canonicalize(TERM))                       # same key, same digest (clients agree)
    assert d != digest(b"another-key", canonicalize(TERM))          # without the key the same digest cannot be produced
    assert d != digest(KEY, canonicalize(INTR))


def test_neighbour_forms():
    forms = neighbor_forms(canonicalize(TERM))
    assert "packetresponder <*> for block <*>" in forms               # last word is a wildcard → consecutive wildcards merge
    assert "<*> for block <*> terminating" in forms
    assert canonicalize(TERM) not in forms


def test_client_sends_digests_only():
    c = ClientParser(KEY).fit([RECV, TERM, SIZE])
    up = c.upload()
    blob = repr(up).lower()
    assert all(re.fullmatch(r"[0-9a-f]{64}", d) for d in up["digests"])
    for secret in ("packetresponder", "receiving", "block", "<blk>", "terminating"):
        assert secret not in blob                                     # template text does not go on the network


def test_same_template_gets_same_id_at_different_clients():
    a = ClientParser(KEY).fit([RECV, TERM])
    b = ClientParser(KEY).fit([TERM, SIZE, RECV])                     # different order, different local numbers
    G, stats = build_dictionary([a.upload(), b.upload()])
    assert a.map_message(RECV, G) == b.map_message(RECV, G) >= FIRST_EVENT_ID
    assert a.map_message(TERM, G) == b.map_message(TERM, G)
    assert stats["vocab_size"] == 3 + 2                         # 3 distinct events + PAD + UNK
    assert sorted(set(G.values())) == [2, 3, 4]                       # sequential ids, PAD = 0 and UNK = 1 reserved


def test_reconciliation_removes_generalisation_gap():
    a = ClientParser(KEY).fit([RECV, TERM])                           # saw only "terminating"
    b = ClientParser(KEY).fit([RECV, TERM, INTR])                     # saw both → its template is "… <*>"
    G0, s0 = build_dictionary([a.upload(), b.upload()], reconcile=False)
    assert a.map_message(TERM, G0) != b.map_message(TERM, G0)         # without reconciliation the same message gets two different ids
    G1, s1 = build_dictionary([a.upload(), b.upload()], reconcile=True)
    assert a.map_message(TERM, G1) == b.map_message(TERM, G1)         # one id with reconciliation
    assert s1["id_count"] == s0["id_count"] - 1 and s1["reconciled_digests"] == 1


def test_locally_unseen_message_found_by_fallback_else_unk():
    a = ClientParser(KEY).fit([RECV, TERM])
    b = ClientParser(KEY).fit([RECV, SIZE])
    G, _ = build_dictionary([a.upload(), b.upload()])
    assert a.map_message(SIZE, G, fallback=False) == UNK_ID           # A never saw this message locally
    assert a.map_message(SIZE, G, fallback=True) == b.map_message(SIZE, G)   # matches the form reported by B
    assert a.map_message("Verification succeeded for <BLK>", G) == UNK_ID    # a message reported by nobody


def test_communication_cost():
    a = ClientParser(KEY).fit([RECV, TERM])
    b = ClientParser(KEY).fit([RECV, SIZE])
    ups = [a.upload(), b.upload()]
    G, _ = build_dictionary(ups)
    cost = protocol_bytes(ups, G)
    n_digests = sum(len(u["digests"]) + sum(len(v) for v in u["neighbors"].values()) for u in ups)
    assert cost["upload"] == 32 * n_digests and cost["download"] == 2 * len(G) * 34
