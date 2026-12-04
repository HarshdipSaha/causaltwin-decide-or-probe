# CartPole checkpoint reading experiment

Test the incremental effect of a single angular-velocity measurement on intervention choice. Use Farama Gymnasium CartPole-v1 1.2.3 with upstream dynamics, actions and termination. The evaluation harness sets a custom recovery starting distribution and enforces a command hold. Scores are for this sensor-gap task, rather than the standard CartPole leaderboard.

## Implementation and test plan

1. Test identical prefixes, public feature masks, and absorbing failure. Fit one common recovery feedback controller on separate randomized action transitions. For each training reset, replay each continuation through the upstream simulator.
2. Fit identical per-action supervised risk estimators to the same training outcomes. One gets the initial position, cart velocity, pole angle, and common opening action. The other gets those fields plus the new angular-velocity reading. Neither receives the post-push angle, which would reveal the missing rate through Euler angle differencing. At the checkpoint either policy picks left or right, holds it for the same duration, and hands off to the same full-state controller.
3. Run development, freeze sources, dependency versions, split and model fingerprint, then execute all held-out seeds once. Compare paired termination rates with both discordant counts and an incident bootstrap interval. Publish complete results and a replay of one discordant pair if one exists.

## Frozen design

The council review added an informed blind baseline that integrates both actions over 25 equally weighted midpoints of the known initial angular-rate prior, using the actual simulator and common recovery. It sees the shared inputs only. A stale-rate baseline uses the same fitted model class and training rows with the pre-push rate in place of the checkpoint rate. The stressed eight-step fresh-vs-trained-blind comparison is the primary comparison. The informed blind arm is a stronger check and the stale arm tests whether measurement timing has independent value.

Both arms receive the same initial public measurements and same randomly assigned one-tick opening force. Alternating observations during the hold are unavailable to both policies. The primary task starts with independent uniform initial cart position ±0.35 m, cart velocity ±0.35 m/s, pole angle ±0.09 rad, and hidden initial pole angular velocity ±1.4 rad/s. Set these states through the evaluation harness after a normal reset. The common pose and rate can point in opposite directions. A secondary standard-reset control uses the upstream default poses. A secondary shorter hold tests sensitivity to the imposed actuator constraint.

The primary endpoint is native pole/cart termination by step 60 (1.2 simulated seconds) through the shared one-step prefix, eight-step hold, and full-state recovery. Four-step holds and default resets are secondary. All controllers use the same force magnitude and discrete action menu. The same two real simulator continuations can score all policies because the simulator is deterministic and the post-hold feedback policy is identical. This is an active intervention benchmark on a third-party simulator. It tests the value of restored telemetry at a fixed checkpoint, with no claim about intervention timing selection or physical equipment.

Train common recovery dynamics on 384 randomly controlled short episodes (seed 73100 onward). Risk training uses 2,048 separate reset seeds from 74000 onward per task, allowing both candidate continuations in each. Development uses 256 from 78000 onward. Confirmatory scoring uses 1,024 per task from 80000 onward. Seeds shared across scenarios are paired only within a scenario. Fit only from upstream public transition readings and termination labels. Report a sham arm with the reading permuted within the opening-action group on held-out episodes, and an oracle choosing the better of two executed continuations for context. Sham and oracle do not participate in the primary comparison.

This task conditions on a declared information gap. Lack of both checkpoints' angle values is essential because the official simulator is deterministic. A device with equivalent velocity telemetry or sufficient measurements to infer velocity may show little added benefit.

[Official CartPole interface](https://gymnasium.farama.org/environments/classic_control/cart_pole/) · [Pinned simulator source](https://github.com/Farama-Foundation/Gymnasium/blob/v1.2.3/gymnasium/envs/classic_control/cartpole.py)
