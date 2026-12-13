<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/board-dark.svg">
  <img src="assets/board-light.svg" width="100%" alt="Line drawing of a chessboard. The eight letters AHMETEFE stand on the first rank, facing a full set of chess pieces.">
</picture>

# Ahmet Efe Kazıcı

I study computer science, in German, at the Turkish-German University in Istanbul. I also play chess.

## On the board

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/king-dark.svg"><img align="left" width="84" src="assets/king-light.svg" alt="King"></picture>

### [TryFinally](https://github.com/emrullah-enis-ctnky/TryFinallyProject)

A programming practice site in the style of LeetCode, built as a team. I work on the judge: it runs your C++, Java or Python inside a locked-down Docker container and has the final word on whether it passes.

`TypeScript` `Next.js` `PostgreSQL` `Docker`

<br clear="left">

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/bishop-dark.svg"><img align="left" width="84" src="assets/bishop-light.svg" alt="Bishop"></picture>

### [Canny edge detector](https://github.com/Aefe46/inf605-canny-edge-detector)

John Canny's 1986 paper, implemented step by step as a group project. OpenCV's version is only there to compare against. This is the code that drew every picture on this page.

`Python` `NumPy` `Jupyter`

<br clear="left">

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/knight-dark.svg"><img align="left" width="84" src="assets/knight-light.svg" alt="Knight"></picture>

### [MindPrint](https://github.com/Aefe46/mind-print)

Git shows what changed. MindPrint keeps the reason: the problem, the decision and the options you turned down. For the moves that look strange six months later.

`React` `Vite` `Tailwind CSS`

<br clear="left">

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/rook-dark.svg"><img align="left" width="84" src="assets/rook-light.svg" alt="Rook"></picture>

### Hermod

A hyperloop pod my student team is preparing for European Hyperloop Week 2027. It only has to go in a straight line, very fast. I'm on the embedded software side, and the code is private for now.

`C++` `ESP32` `STM32`

<br clear="left">

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/pawn-dark.svg"><img align="left" width="84" src="assets/pawn-light.svg" alt="Pawn"></picture>

### Smaller moves

[Breakout](https://github.com/Aefe46/INF202-Breakout), the arcade game, in Java with libGDX.<br>
[Mini Katalog](https://github.com/Aefe46/mini_katalog), a product catalogue app in Flutter.

<br clear="left">

## Your move

I'm on [LinkedIn](https://www.linkedin.com/in/ahmet-efe-kazici). Write in Turkish, German or English.

<details>
<summary>How the drawings are made</summary>
<br>

1. [`scene.py`](build/scene.py) models the board, the pieces and the letters, and renders them as a plain grayscale image.
2. [`draw.py`](build/draw.py) passes that image to our [Canny implementation](https://github.com/Aefe46/inf605-canny-edge-detector): smoothing, gradient, non-maximum suppression, hysteresis.
3. The remaining edge pixels are joined into lines, coloured by gradient direction and saved as SVG.

The page uses no badges, counters or other outside services. To redraw it:

```bash
pip install numpy opencv-python vtk fonttools
python build/draw.py path/to/inf605-canny-edge-detector
```

</details>
