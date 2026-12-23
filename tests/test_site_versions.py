import json
from scripts.remote_site.site_versions import versions

PROGRAM=dict(kind="program", coordination="mount", revision=19, base="x", implementation="i",runq="new")


def test_version_read_only_empty_installation(tmp_path):
    result=versions(PROGRAM,tmp_path)
    assert result["coordinator"]["match"]=="unknown"
    assert result["registered"] is None
    assert not list(tmp_path.iterdir())


def test_version_keeps_unseen_expired_and_mixed_releases_separate(tmp_path):
    area=tmp_path/"authority"
    area.mkdir()
    ok=dict(revision="19",executor="new",lease=20,at=95)
    (area/"display.json").write_text(json.dumps(dict(a=ok,b=dict(ok,revision=18),
        c=dict(ok,at=80),d=dict(ok,executor=None),e=dict(ok,executor="old"))))
    (area/"status.json").write_text(json.dumps(dict(ok,revision=19,listed=9,workers=6)))
    result=versions(PROGRAM,tmp_path,now=100)
    assert result["coordinator"]["match"]=="current"
    assert result["instances"]==dict(current=1,other=2,unknown=1,stale=1)
    assert result["registered"]==9 and result["samples"]==6
