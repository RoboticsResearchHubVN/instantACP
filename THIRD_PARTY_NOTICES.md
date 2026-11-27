# Third-party notices

## ACP implementation by Vu Dinh Quang

instantACP started from the ACP implementation of Vu Dinh Quang: the attention-based contact planner and contact tracker for the G1 on box terrain (mjlab). `src/instantacp/`
and `tools/urdf_to_mjcf.py` are derived from it. That code is distributed under the MIT License of
supermimic_vibed, reproduced in the next section.

## supermimic_vibed

That implementation, and through it instantACP, builds on [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed),
an unofficial reimplementation of SuperMimic by Chong Zhang. Portions are used under its MIT License, reproduced
below as that license requires.

```
MIT License

Copyright (c) 2026 ETH Zurich, Chong Zhang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## InstantTrack

The training-loop changes of instantACP come from [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack)
(MIT License).

## BlinkMimic

Parts of the InstantTrack training loop used here (Muon optimizer, fused rotation products) include code from
[BlinkMimic](https://github.com/fuyichen0725/blinkmimic) by Fuyi Chen, used under its MIT License:

```
MIT License

Copyright (c) 2026 Fuyi Chen

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Dependencies and data (not redistributed)

- [mjlab](https://github.com/mujocolab/mjlab), [MuJoCo](https://github.com/google-deepmind/mujoco),
  [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) and [Warp](https://github.com/NVIDIA/warp) are installed as
  dependencies under the Apache-2.0 License.
- The motion clips come from [PHP parkour](https://github.com/amazon-far/php_parkour) (Apache-2.0) and the Unitree G1
  description (BSD-3-Clause). `tools/download_data.sh` downloads them; they are not part of this repository.
