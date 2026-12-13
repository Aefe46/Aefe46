"""The 3D chess set behind the profile drawings. Renders plain grayscale images with VTK."""
import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy
from fontTools.ttLib import TTFont
from fontTools.pens.recordingPen import DecomposingRecordingPen

FONT = "C:/Windows/Fonts/ROCKB.TTF"

# Lathe profiles: (radius, height) from the foot to the top, in board squares.
FOOT = [(0, 0), (.36, 0), (.36, .07), (.31, .11), (.31, .15), (.25, .20)]
PIECES = {}


def ball(radius, centre, start=-60, stop=90, n=16):
    return [(radius * np.cos(a), centre + radius * np.sin(a)) for a in np.radians(np.linspace(start, stop, n))]


PIECES["pawn"] = FOOT + [(.15, .32), (.11, .52), (.19, .56), (.19, .60), (.09, .63)] + ball(.17, .78)
PIECES["rook"] = FOOT + [(.20, .30), (.17, .72), (.25, .80), (.25, 1.02), (.17, 1.02), (.17, .92), (0, .92)]
PIECES["bishop"] = FOOT + [(.15, .35), (.10, .78), (.20, .83), (.20, .87), (.10, .91), (.15, .97), (.18, 1.05),
                           (.18, 1.12), (.155, 1.20), (.11, 1.28), (.05, 1.35)] + ball(.055, 1.38, -40)
PIECES["queen"] = FOOT + [(.17, .35), (.11, .95), (.21, 1.01), (.21, 1.05), (.12, 1.10), (.15, 1.22), (.23, 1.42),
                          (.17, 1.42), (.10, 1.47)] + ball(.065, 1.53, -30)
PIECES["king"] = FOOT + [(.18, .35), (.12, 1.00), (.22, 1.06), (.22, 1.10), (.13, 1.15), (.15, 1.28), (.21, 1.46),
                         (.10, 1.54), (0, 1.55)]

# Knight head seen from the side, (x, z), nose pointing to -x.
KNIGHT = [(.20, .18), (.25, .34), (.26, .55), (.23, .78), (.15, .97), (.04, 1.08), (-.03, 1.20), (-.07, 1.08),
          (-.17, .97), (-.27, .80), (-.35, .68), (-.34, .58), (-.25, .55), (-.18, .61), (-.07, .62), (-.02, .57),
          (-.08, .44), (-.18, .32), (-.20, .18)]


def polydata(points, cells):
    data, pts, polys = vtk.vtkPolyData(), vtk.vtkPoints(), vtk.vtkCellArray()
    for p in points:
        pts.InsertNextPoint(*p)
    for cell in cells:
        polys.InsertNextCell(len(cell), cell)
    data.SetPoints(pts)
    data.SetPolys(polys)
    return data


def lathe(profile, n=96):
    pts, cells = [], []
    for r, z in profile:
        for a in np.linspace(0, 2 * np.pi, n, endpoint=False):
            pts.append((r * np.cos(a), r * np.sin(a), z))
    for i in range(len(profile) - 1):
        for j in range(n):
            k = (j + 1) % n
            cells.append((i * n + j, i * n + k, (i + 1) * n + k, (i + 1) * n + j))
    return polydata(pts, cells)


def extrude(contours, depth):
    """Upright slab from closed (x, z) contours, centred on y = 0."""
    pts, lines = vtk.vtkPoints(), vtk.vtkCellArray()
    for contour in contours:
        ids = [pts.InsertNextPoint(x, z, 0) for x, z in contour]
        lines.InsertNextCell(len(ids) + 1, ids + ids[:1])
    flat = vtk.vtkPolyData()
    flat.SetPoints(pts)
    flat.SetLines(lines)
    tri = vtk.vtkContourTriangulator()
    tri.SetInputData(flat)
    ext = vtk.vtkLinearExtrusionFilter()
    ext.SetInputConnection(tri.GetOutputPort())
    ext.SetExtrusionTypeToVectorExtrusion()
    ext.SetVector(0, 0, depth)
    t = vtk.vtkTransform()
    t.RotateX(90)
    t.Translate(0, 0, -depth / 2)
    out = vtk.vtkTransformPolyDataFilter()
    out.SetTransform(t)
    out.SetInputConnection(ext.GetOutputPort())
    out.Update()
    return out.GetOutput()


def smooth_closed(points, n=10):
    p, out = np.array(points), []
    for i in range(len(p)):
        a, b, c, d = p[i - 1], p[i], p[(i + 1) % len(p)], p[(i + 2) % len(p)]
        for t in np.arange(n) / n:
            out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return out


def letter(char, height, max_width):
    font = TTFont(FONT)
    glyphs = font.getGlyphSet()
    pen = DecomposingRecordingPen(glyphs)
    glyphs[font.getBestCmap()[ord(char)]].draw(pen)
    contours, cur = [], []
    for op, args in pen.value:
        if op == "moveTo":
            cur = [args[0]]
        elif op == "lineTo":
            cur.append(args[0])
        elif op == "qCurveTo":
            start, ctrl = cur[-1], list(args[:-1])
            ends = [tuple((np.array(a) + b) / 2) for a, b in zip(ctrl, ctrl[1:])] + [args[-1]]
            for c, e in zip(ctrl, ends):
                for t in np.linspace(0, 1, 9)[1:]:
                    cur.append(tuple((1 - t) ** 2 * np.array(start) + 2 * t * (1 - t) * np.array(c) + t * t * np.array(e)))
                start = e
        elif op == "closePath":
            contours.append(cur)
    xy = np.concatenate([np.array(c) for c in contours])
    lo, hi = xy.min(0), xy.max(0)
    sz = height / (hi[1] - lo[1])
    sx = min(sz, max_width / (hi[0] - lo[0]))
    mid = (lo[0] + hi[0]) / 2
    return [[((x - mid) * sx, (y - lo[1]) * sz) for x, y in c] for c in contours]


CAMERA = (4, -11.5, 7.4), (4, 2.75, .62), 17.9


class Scene:
    def __init__(self):
        self.ren = vtk.vtkRenderer()
        self.ren.SetBackground(1, 1, 1)
        self.ren.RemoveAllLights()
        self.ren.AutomaticLightCreationOff()

    def light(self, x, y, z, power):
        l = vtk.vtkLight()
        l.SetLightTypeToSceneLight()
        l.SetPositional(False)
        l.SetPosition(x, y, z)
        l.SetFocalPoint(0, 0, 0)
        l.SetIntensity(power)
        self.ren.AddLight(l)

    def add(self, data, tone, at=(0, 0, 0), turn=0, crease=35, ambient=.25):
        normals = vtk.vtkPolyDataNormals()
        clean = vtk.vtkCleanPolyData()
        clean.SetInputData(data)
        normals.SetInputConnection(clean.GetOutputPort())
        normals.SetFeatureAngle(crease)
        normals.AutoOrientNormalsOn()
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(normals.GetOutputPort())
        mapper.ScalarVisibilityOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.SetPosition(*at)
        actor.RotateZ(turn)
        p = actor.GetProperty()
        p.SetColor(tone, tone, tone)
        p.SetAmbient(ambient)
        p.SetDiffuse(1 - ambient)
        self.ren.AddActor(actor)

    def piece(self, name, tone, at=(0, 0, 0), turn=0):
        if name == "knight":
            self.add(lathe(FOOT + [(.0, .20)]), tone, at, turn)
            self.add(extrude([smooth_closed(KNIGHT)], .24), tone, at, turn)
            for side in (-1, 1):  # eye
                eye = vtk.vtkSphereSource()
                eye.SetRadius(.035)
                eye.SetCenter(-.12, side * .12, .86)
                eye.SetThetaResolution(24); eye.SetPhiResolution(24)
                eye.Update()
                self.add(eye.GetOutput(), 1 - tone, at, turn)
            return
        self.add(lathe(PIECES[name]), tone, at, turn)
        if name == "king":
            for w, h, z in ((.07, .30, 1.53), (.22, .07, 1.67)):
                self.add(extrude([[(-w / 2, z), (w / 2, z), (w / 2, z + h), (-w / 2, z + h)]], .07), tone, at, turn)
        if name == "rook":
            for a in range(0, 360, 60):
                r = np.radians(a)
                self.add(extrude([[(-.075, 1.0), (.075, 1.0), (.075, 1.12), (-.075, 1.12)]], .08), tone,
                         (at[0] - .21 * np.sin(r), at[1] + .21 * np.cos(r), at[2]), a)

    def render(self, size, eye, target, angle):
        cam = self.ren.GetActiveCamera()
        cam.SetPosition(*eye)
        cam.SetFocalPoint(*target)
        cam.SetViewUp(0, 0, 1)
        cam.SetViewAngle(angle)
        self.ren.ResetCameraClippingRange()
        win = vtk.vtkRenderWindow()
        win.SetOffScreenRendering(1)
        win.SetMultiSamples(8)
        win.SetSize(*size)
        win.AddRenderer(self.ren)
        win.Render()
        grab = vtk.vtkWindowToImageFilter()
        grab.SetInput(win)
        grab.ReadFrontBufferOff()
        grab.Update()
        img = grab.GetOutput()
        w, h, _ = img.GetDimensions()
        return vtk_to_numpy(img.GetPointData().GetScalars()).reshape(h, w, -1)[::-1, :, 0].copy()


def name_on_the_first_rank(size):
    s = Scene()
    s.light(-3, -6, 4, .75)
    s.light(5, -2, 7, .35)
    for x in range(8):
        for y in range(8):
            tone = .42 if (x + y) % 2 == 0 else .93
            s.add(polydata([(x, y, 0), (x + 1, y, 0), (x + 1, y + 1, 0), (x, y + 1, 0)], [(0, 1, 2, 3)]), tone, ambient=.5)
    b = -.3  # board thickness
    s.add(polydata([(0, 0, b), (8, 0, b), (8, 0, 0), (0, 0, 0)], [(0, 1, 2, 3)]), .55)
    for x, char in enumerate("AHMETEFE"):
        outline = letter(char, 1.4, .74)
        s.add(extrude(outline, .2), .85, (x + .5, .5, 0), ambient=.45)
        # near-black front plate, so the letter shape stands out from any square behind it
        s.add(extrude(outline, .01), .06, (x + .5, .39, 0), ambient=1)
    for x, name in enumerate(["rook", "knight", "bishop", "queen", "king", "bishop", "knight", "rook"]):
        s.piece(name, .35, (x + .5, 7.5, 0), 25 if name == "knight" else 0)
        s.piece("pawn", .35, (x + .5, 6.5, 0))
    return s.render(size, *CAMERA)


def name_mask(size):
    """Same camera, letter fronts only: tells the tracer which edges belong to the name."""
    s = Scene()
    for x, char in enumerate("AHMETEFE"):
        s.add(extrude(letter(char, 1.4, .74), .01), 0, (x + .5, .39, 0))
    return s.render(size, *CAMERA) < 128


def single_piece(name, size):
    s = Scene()
    s.light(-4, -5, 4, .8)
    s.light(6, -2, 5, .3)
    s.piece(name, .62, turn=-18 if name == "knight" else 12)
    return s.render(size, (0, -7, 2.4), (0, 0, .86), 17)

