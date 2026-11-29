import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import tide_batch_trial as trial
import tide_batch_trials_controller as study
from tide_72h_pilots import backend_pair, paired
from tide_portable import sha, write


def test_local_comparison_needs_the_same_training_windows_parent_and_selection():
    ref=dict(parent='formal',seed=7,tokens=8192,selection_tokens=4096,initialization='init',
             train_window_multiset='windows',schedule_tokens=12*study.MI,nll=8.4)
    assert paired(ref,None)['state']=='awaiting_pair'
    assert abs(paired(ref,{**ref,'nll':8.41})['delta_nll']-.01)<1e-12
    for k in ('parent','tokens','selection_tokens','train_window_multiset','seed','initialization','schedule_tokens'):
        assert paired(ref,{**ref,k:None})=={'state':'incomparable','field':k}


def test_backend_comparison_waits_for_the_matched_cpu_exposure(tmp_path):
    evaluation=dict(split='selection',tokens=16384,status='completed',nll=5.)
    ref=dict(training_tokens=study.MI,selection=evaluation,initialization='same')
    write(tmp_path/'plan.json',dict(target=study.MI,tasks={'arm':dict(fingerprint='task',seed=1,reference=ref)}))
    assert backend_pair(tmp_path)['arm']['state']=='awaiting_endpoint'
    out=tmp_path/'outputs/arm'
    write(out/'project-verdict.json',dict(status='completed',fingerprint='task'))
    result=dict(task_sha256='task',training=dict(tokens=study.MI,tokens_per_second=60),
                validation_final={**evaluation,'nll':5.01},initialization=dict(parameter_sha256='same'),
                health=dict(eligible=True),recovery=dict(checkpoint_load=dict(status='exact')),wall_seconds=20000)
    write(out/'result.json',result)
    assert abs(backend_pair(tmp_path)['arm']['delta_nll']-.01)<1e-12
    result['training']['tokens']-=256
    write(out/'result.json',result)
    assert backend_pair(tmp_path)['arm']['state']=='invalid_endpoint'


def endpoint(nll, rate, seed, tokens=study.MI):
    return dict(status="completed", training=dict(tokens=tokens, segment_tokens=tokens),
                worker_wall_seconds=tokens/rate, initialization_sha256=str(seed),
                selection=dict(nll=nll, split="selection", tokens=16384))


def test_quality_requires_two_individually_qualified_equal_exposure_pairs():
    results = {}
    for seed in study.SEEDS:
        for batch, loss in [(2, 5.), (16, 5.01)]:
            results[study.case("quality", 484, batch, seed)] = endpoint(loss, 70, seed)
    check = lambda: study.compare("quality", 484, 16, results)["state"]
    assert check() == "passed"
    large = results[study.case("quality", 484, 16, study.SEEDS[1])]
    large["worker_wall_seconds"] = study.MI/40
    assert check() == "outside_margin_or_time"
    large["worker_wall_seconds"] = study.MI/70
    large["selection"]["nll"] += .02
    assert check() == "outside_margin_or_time"
    large["training"]["tokens"] -= 256
    assert check() == "invalid_endpoint"
    large["training"]["tokens"] = study.MI
    large["initialization_sha256"] = "different"
    assert check() == "initialization_mismatch"
    del results[study.case("quality", 484, 2, study.SEEDS[1])]
    assert check() == "awaiting_pairs"


def test_native_worker_owns_creation_of_its_output_directory(tmp_path, monkeypatch):
    root = tmp_path/"release"
    case = "screen-484-g2-s2026112021"
    path = root/"frozen/tasks"/(case+".json")
    task = dict(id=case, model_id="subject", seed=5, batch_size=2, sequence_length=128, target_tokens=4096, eval_tokens=512)
    write(path, task)
    manifest = dict(study="study", native={case:dict(sha256=sha(path), parent="parent", kind="screen", seconds=300)})
    monkeypatch.setattr(trial, "ROOT", root)
    for key, value in dict(MAFLOW_RUN="cloud-job", RUNQ_DEVICE="npu:0", RUNQ_JOB_ID="12").items():
        monkeypatch.setenv(key, value)

    def worker(command, **kwargs):
        output = Path(command[command.index("--output")+1])
        output.mkdir(exist_ok=False)
        write(output/"project-verdict.json", dict(status="completed", fingerprint=sha(path)))
        write(output/"result.json", dict(training=dict(tokens=4096), validation_final=dict(tokens=512,nll=5.,split="selection"),
              health=dict(eligible=True), recovery=dict(checkpoint_load=dict(status="exact"))))
        return type("Process", (), {"returncode":0})()

    monkeypatch.setattr(trial.subprocess, "run", worker)
    result = trial.native(case, tmp_path/"observations", manifest)
    assert result["status"] == "completed" and result["worker_exit"] == 0


def test_continuation_wall_rate_includes_both_equal_exposure_segments():
    seed = study.SEEDS[0]
    rows = {study.case("follow",484,b,seed):endpoint(5.,100,seed,2*study.MI) for b in (2,16)}
    for row in rows.values():
        row["training"]["segment_tokens"] = study.MI
        row["worker_wall_seconds"] = study.MI/100
    assert study.compare("follow",484,16,rows,(seed,))["state"] == "invalid_continuation"
    rows[study.case("quality",484,16,seed)] = endpoint(5.,20,seed)
    decision = study.compare("follow",484,16,rows,(seed,))
    assert decision["state"] == "outside_margin_or_time"
    assert round(decision["pairs"][0]["candidate_wall_rate"],2) == 33.33


def test_following_batch_waits_for_full_qualification_and_reuses_a_slow_control(tmp_path, monkeypatch):
    controller = study.Study.__new__(study.Study)
    controller.path = tmp_path/"state.json"
    monkeypatch.setattr(controller,"persist",lambda:write(controller.path,controller.state))
    controller.config = dict(full_name="tide-r3-test-batch-fullpair", full_lease_seconds=74*3600,
                             jobs={"484":dict(pool_id="car")})
    results = {study.case("quality", family, 2, study.SEEDS[0]):endpoint(5., 20, study.SEEDS[0])
               for family in (484, 387)}
    controller.state = dict(jobs={}, comparisons={}, results=results)
    opened = []
    def open_job(*args):
        opened.append(args)
        return {"id":str(len(opened))}
    monkeypatch.setattr(study, "cli", open_job)
    monkeypatch.setattr(controller, "formal_reference", lambda _:None)
    qualified = [(484,16),(387,8)]
    assert controller.validations(qualified) is False and len(opened) == 1
    assert controller.state["validations"]["full"]["use_original"]
    results[study.case("full",484,16,study.FORMAL_SEED)] = endpoint(5.01, 100, study.FORMAL_SEED, study.FULL)
    assert controller.validations(qualified) is True and len(opened) == 1
    monkeypatch.setattr(controller,"formal_reference",lambda _:endpoint(5., 20, study.FORMAL_SEED, study.FULL))
    assert controller.validations(qualified) is False and len(opened) == 2
    assert controller.state["comparisons"]["full"]["state"] == "passed"
    assert controller.state["validations"]["rollout-387"]["use_original"]
    controller.validations(qualified)
    assert len(opened) == 2


def test_unused_pilot_time_can_fund_only_one_bounded_small_job(tmp_path, monkeypatch):
    controller = study.Study.__new__(study.Study)
    controller.path = tmp_path/"state.json"
    monkeypatch.setattr(controller,"persist",lambda:write(controller.path,controller.state))
    controller.config = dict(full_name="tide-r3-test-batch-fullpair", initial_cloud_chip_hours=2)
    controller.state = dict(jobs={"484":dict(chips=2,seconds=3600,pool_id="car")}, validations={}, claims={})
    controller.plan = {"native":{"arm":{"kind":"quality"}}}
    nodes = {"484":{"phase":"Completed","started":1,"elapsed_seconds":3000}}
    opens = []
    monkeypatch.setattr(study, "cli", lambda *args: opens.append(args) or {"id":"id"})
    controller.recover_unplaced_pairs(nodes,[("arm",700)])
    assert not opens
    controller.recover_unplaced_pairs(nodes,[("arm",300)])
    controller.recover_unplaced_pairs(nodes,[("arm",300)])
    assert len(opens) == 1 and controller.state["jobs"]["topup"]["seconds"] <= 600


def test_borrow_only_named_arms_once_on_idle_chips(monkeypatch):
    controller = study.Study.__new__(study.Study)
    controller.state = dict(jobs={"borrowed":dict(keys=["a","b","c","d"])}, results={},
                            claims={"a":dict(label="dedicated", receipt=True)})
    controller.plan = dict(study="study", native={k:dict(kind="quality") for k in "abcd"})
    monkeypatch.setattr(controller, "persist", lambda: None)
    submissions = []
    def submit(key, claim):
        submissions.append(key)
        claim["receipt"] = True
    monkeypatch.setattr(controller,"submit",submit)
    node = dict(idle_chips=2, deadline=study.time.time()+1000, tasks={})
    choices=[(k,400) for k in "abcde"]
    controller.dispatch_project("borrowed",node,choices)
    controller.dispatch_project("borrowed",node,choices)
    assert submissions == ["b","c"]
    node.update(idle_chips=1,tasks={"study-b":"running","study-c":"running"})
    controller.dispatch_project("borrowed",node,choices)
    assert submissions == ["b","c","d"]


def test_early_wave_charges_outstanding_leases_in_full(monkeypatch):
    controller = study.Study.__new__(study.Study)
    controller.config = dict(full_name="tide-test-fullpair", initial_cloud_chip_hours=4)
    jobs = {"484":dict(chips=2,seconds=3600,pool_id="car"), "475":dict(chips=2,seconds=3600)}
    controller.state = dict(jobs=jobs, validations={}, results={},
                            claims={str(i):dict(label="484",created=study.time.time(),seconds=3000) for i in (1,2)})
    controller.plan = {"native":{"arm":{"kind":"quality"}}}
    nodes = {"484":{"phase":"Running","started":1,"accepting":True},
             "475":{"phase":"Completed","started":1,"elapsed_seconds":2900}}
    monkeypatch.setattr(controller,"persist",lambda:None)
    monkeypatch.setattr(study, "cli", lambda *args: {"id":"extra"})
    controller.recover_unplaced_pairs(nodes,[("arm",500)])
    assert "spare" not in jobs
    controller.recover_unplaced_pairs(nodes,[("arm",400)])
    assert jobs["spare"]["seconds"] <= 700
