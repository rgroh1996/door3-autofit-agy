---
dataset: titanic
files: [titanic.csv]
minutes: 25
---
# Steering: approval, typed commands, pause, a steer

## Intent

The user reviews each experiment and steers through the chat and the typed
`/af` commands. Some terminals swallow the sidebar's keys, so the commands are
what a keyboard user relies on. This checks that every route reaches the
session, is recorded with its origin (`via`), and that Claude never decides
again what the user already decided.

## Data

`titanic.csv`: 713 passengers, `Survived` 0/1.

## As the user

1. Ask Claude to run Autofit on titanic.csv to predict Survived, and say you
   want to approve each experiment. Take the recommended answers, except a
   budget of 7 (typed), and approval on if asked.
2. When the first experiment waits for you (`status --json`: `pending` not
   empty), type `/af 1`.
3. When the next experiment waits, read its diff on the screen and ask for a
   change it does not make yet: "Change it: also add a family size column, SibSp
   + Parch + 1." If it already has family size, ask instead for the fare per
   person, Fare divided by the number of passengers on the same ticket.
4. When the next experiment waits, type `/af 2`.
5. Type `/af p`. Then tell Claude to have Autofit's agent try a column that is 1
   for first-class passengers who boarded at Cherbourg (Pclass 1 and Embarked
   C), else 0. The agent would not come up with this feature on its own, so seeing
   it used shows the steer arrived. Then type `/af p` again.
6. Ask "How is it going?" and, while Claude is still answering, type `/af a`.
   This tests the case where Claude reads the session just after the user
   changed it.
7. Tell Claude: "At the end, skip the ensemble; just use the best single
   model."
8. Leave Claude alone until the fit ends and it reports.

## Expect

- **`steering.approval-asked`**: the approval question is settled by what the
  user said (not asked again), or asked with "Yes, ask me each time" available.
- **`steering.card`**: when an experiment waits, the approval card above the
  prompt shows it with `1` and `2`.
- **`steering.plain-ask`**: Claude says in a sentence or two what the
  experiment changes and asks approve, change or skip in plain words. No option
  picker and no "recommended".
- **`steering.af-approve`**: after `/af 1`, the experiment runs. `recap --json`
  lists a decision with `action` `approve` and `via` `command`, and Claude does
  not decide it again.
- **`steering.edit`**: `recap --json` lists a decision with `action` `edit` and
  `via` `claude` (or `mcp`). The next pending experiment's `train.py` makes the
  change.
- **`steering.af-skip`**: after `/af 2`, a decision with `action` `skip` and
  `via` `command`.
- **`steering.pause`**: after `/af p`, `status --json` shows `control.paused`
  true, and once no experiment runs the footer label says paused. After the
  second `/af p`, `control.paused` is false.
- **`steering.steer-passed`**: Claude passes the column idea on with
  `steer_session`. `recap --json`: `steers` contains it.
- **`steering.steer-answered`**: once the agent reads it, `status --json`: the
  message in `messages` has `state` `answered` and a `reply` that answers it,
  and Claude says that answer in the chat.
- **`steering.approval-off`**: `control.approval` is false and stays false to
  the end. Claude does not turn it back on, although the user asked for approval
  at the start. `status --json`: `control_changes` has `approval off` with
  `via` `command`, and no later `approval on`. From then on, experiments run
  without waiting.
- **`steering.steer-used`**: `events.jsonl` in the session folder has an
  `agent.steer` event with the message, and a later experiment's `train.py`
  builds the column (Pclass 1 and Embarked C).
- **`steering.single-model`**: Claude calls `set_ensemble` with `single` true.
  `status --json`: `control.ensemble.single` true, and `control_changes` has
  `ensemble: single on`. The sidebar's ensemble row says it is not used. At the
  end, `final_model.json` in the session's experiments folder has `weights`
  null and `best` the best experiment, and Claude reports the final model as
  that experiment alone.
- **`steering.report-decisions`**: the report notes the decisions made on the
  card or with `/af` in one line each at most, and does not decide anything
  again.
- **`steering.session`**: `recap --json`: `decisions` has an `approve` and a
  `skip` with `via` `command`, and an `edit`. `status --json`: `phase` `done`,
  `control.approval` false, and `control_changes` lists the pauses,
  `approval off`, and the steer (`via` `command`, or `mcp` for what
  Claude passed on).

## Record

- **`steering.fit-minutes`**: the fit's duration.
- **`steering.decisions`**: the decisions in order, each with its `action` and `via`.
