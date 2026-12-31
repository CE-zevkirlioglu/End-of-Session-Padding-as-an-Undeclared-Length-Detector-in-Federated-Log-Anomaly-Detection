from fllog.parsing import (
    FIRST_EVENT_ID, DrainParser, hdfs_block_ids, mask_content, parse_bgl_line, parse_hdfs_line,
)

HDFS_1 = "081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1608999687919862906 src: /10.250.19.102:54106 dest: /10.250.19.102:50010"
HDFS_2 = "081109 203518 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /mnt/hadoop/mapred/system/job_200811092030_0001/job.jar. blk_-1608999687919862906"
BGL_1 = "- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.363779 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected"
BGL_2 = "KERNDTLB 1118536327 2005.06.11 R30-M0-N9-C:J16-U01 2005-06-11-17.32.07.581048 R30-M0-N9-C:J16-U01 RAS KERNEL FATAL data TLB error interrupt"


def test_hdfs_header_parsing():
    p = parse_hdfs_line(HDFS_1)
    assert (p.date, p.time, p.pid, p.level) == (81109, 203518, 143, "INFO")
    assert p.component == "dfs.DataNode$DataXceiver"
    assert p.content.startswith("Receiving block blk_-1608999687919862906")
    # only the first separator splits the component even if ": " occurs in the content
    assert parse_hdfs_line(HDFS_2).content.startswith("BLOCK* NameSystem.allocateBlock: /mnt")
    assert parse_hdfs_line("malformed line") is None


def test_bgl_header_parsing():
    p = parse_bgl_line(BGL_1)
    assert p.label == "-" and p.epoch == 1117838570 and p.node == "R02-M1-N0-C:J12-U11"
    assert (p.type, p.component, p.level) == ("RAS", "KERNEL", "INFO")
    assert p.content == "instruction cache parity error corrected"
    q = parse_bgl_line(BGL_2)
    assert q.label == "KERNDTLB" and q.level == "FATAL" and q.content == "data TLB error interrupt"
    assert parse_bgl_line("x y") is None


def test_hdfs_masking():
    assert mask_content("HDFS", parse_hdfs_line(HDFS_1).content) == "Receiving block <BLK> src: <IP> dest: <IP>"
    assert mask_content("HDFS", parse_hdfs_line(HDFS_2).content) == "BLOCK* NameSystem.allocateBlock: <PATH> <BLK>"
    assert mask_content("HDFS", "Received block blk_7 of size 91178 from /10.250.10.6") == "Received block <BLK> of size <NUM> from <IP>"
    assert mask_content("HDFS", "PacketResponder 1 for block blk_-5 terminating") == "PacketResponder <NUM> for block <BLK> terminating"


def test_bgl_masking():
    assert mask_content("BGL", "generating core.2486") == "generating <CORE>"
    assert mask_content("BGL", "instruction address: 0x00004ed8") == "instruction address: <HEX>"
    assert mask_content("BGL", "iar 003a9274 dear 00ff9ba8") == "iar <HEX> dear <HEX>"
    assert mask_content("BGL", "critical input interrupt (unit=0x0b bit=0x03): warning for torus x- wire") == \
        "critical input interrupt (unit=<HEX> bit=<HEX>): warning for torus x- wire"
    assert mask_content("BGL", "10738 total interrupts. 0 critical input interrupts.") == "<NUM> total interrupts. <NUM> critical input interrupts."
    # digits inside words are not touched
    assert mask_content("BGL", "data TLB error interrupt on r3") == "data TLB error interrupt on r3"


def test_block_ids():
    assert hdfs_block_ids("Receiving block blk_-16 src") == [-16]
    assert hdfs_block_ids("ask to delete blk_1 blk_2 blk_1") == [1, 2]
    assert hdfs_block_ids("no block here") == []


def test_drain_fit_and_match():
    train = [
        "Receiving block <BLK> src: <IP> dest: <IP>",
        "PacketResponder <NUM> for block <BLK> terminating",
        "Received block <BLK> of size <NUM> from <IP>",
        "PacketResponder <NUM> for block <BLK> Interrupted.",
    ]
    d = DrainParser(depth=4, sim_th=0.5).fit(train)
    ids = [d.match(m) for m in train]
    assert all(i is not None and i >= FIRST_EVENT_ID for i in ids)
    assert ids[0] != ids[2]
    # the same message always gets the same id
    assert d.match(train[0]) == ids[0]
    # a message unseen in training matches no template → the caller maps it to UNK
    assert d.match("Unexpected error trying to delete block <BLK> BlockInfo not found in volumeMap.") is None
    assert set(d.templates()) == set(i for i in ids)


def test_thunderbird_line_parsed_and_masked():
    from fllog.parsing import mask_content, parse_tbird_line

    p = parse_tbird_line("- 1131566461 2005.11.09 dn228 Nov 9 12:01:01 dn228/dn228 crond(pam_unix)[2915]: session closed for user root")
    assert (p.label, p.epoch, p.node, p.component) == ("-", 1131566461, "dn228", "crond(pam_unix)")
    assert p.content == "crond(pam_unix): session closed for user root"
    q = parse_tbird_line("VAPI 1135628543 2005.12.26 dn866 Dec 26 12:22:23 dn866/dn866 kernel: MOSAL(1): va = 0x97A3000 from an690 at 10.0.0.1")
    assert q.label == "VAPI" and mask_content("Thunderbird", q.content) == "kernel: MOSAL(<NUM>): va = <HEX> from <NODE> at <IP>"
    assert parse_tbird_line("malformed line") is None
