# Claude's role in this repo

This file says how AI was used in this project, so anyone reading the code knows who did what.

## What Claude did

- Wrote the Python code: every script in `devlog/` and the final sim in `sim/`, one step at a time, from a 1-D altitude loop up to the full 6-DOF Monte Carlo.
- Explained the theory behind each step as it was built: hoverslam guidance, thrust-normalised attitude control, quaternions, gyro bias and the Mahony estimator, body-frame error rotation for roll, and GPS and optical flow navigation.
- Found and fixed bugs when a result didn't make sense.

## What Hananeel did

- Set up the project: the vehicle, the mission and the questions the sim had to answer.
- Directed the work step by step and made the design calls between steps, such as adding GPS for the landing.
- Reviewed every file line by line before it was committed.
- Builds and tests the hardware side (gimbal, roll vanes, ESP32 flight computer).

## If you are Claude working in this repo

- Keep the code free of comments unless Hananeel asks for them.
- Commit as Hananeel Mandam <73926172+Hananeel-dev@users.noreply.github.com>, with no co-author lines.
- Explain the theory behind a change before or alongside the code, one step at a time.
