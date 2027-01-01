"""The page in the browser: shows the robot, its world and what the lidar sees, and drives the robot by hand."""

import logging
import math
import threading
import time
import webbrowser

import mujoco
import numpy as np
import viser
from viser.transforms import SO3

from go2_sim import lidar
from go2_sim.robot import Robot

BACKGROUND = (255, 255, 255)  # viser's own in light mode; the fog must match it
ACCENT = (56, 132, 255)
CLOUDS_SHOWN = 12
HEIGHT_COLORS = np.array([[110, 125, 215], [200, 50, 130], [255, 140, 30]])  # lidar points at 0, 0.6 and 2.7 m
FOLLOW_SHARE = 0.15  # part of the distance to the robot covered in each frame, to hide the sway of its steps
VISIBLE_CHANGE = 0.0005  # metres, or the same in a quaternion
PATH_STEP = 0.05
MAX_PATH_POINTS = 4000
# where the camera goes and what it looks at, with the robot at the origin; Free leaves it where it is
CAMERAS = {
    "Follow": ((-2.0, -1.7, 3.0), (0.4, 0.0, 0.2)),
    "Behind": ((-1.7, 0.0, 2.1), (0.5, 0.0, 0.1)),
    "Above": ((-0.01, 0.0, 9.0), (0.0, 0.0, 0.0)),
    "Free": None,
}

# as they lie on the keyboard: name, key, icon, share of the chosen speed forward, left and turning left
DIRECTIONS = [
    ("Slide left", "U", viser.Icon.ARROW_BAR_TO_LEFT, (0, 1, 0)),
    ("Forward", "I", viser.Icon.ARROW_UP, (1, 0, 0)),
    ("Slide right", "O", viser.Icon.ARROW_BAR_TO_RIGHT, (0, -1, 0)),
    ("Turn left", "J", viser.Icon.ROTATE, (0, 0, 1.5)),
    ("Backward", "K", viser.Icon.ARROW_DOWN, (-1, 0, 0)),
    ("Turn right", "L", viser.Icon.ROTATE_CLOCKWISE, (0, 0, -1.5)),
]
BUTTON_HOLD = 0.3  # seconds; a held button repeats every 0.1 s
KEY_HOLD = 0.7  # a held key starts to repeat only after about 0.5 s
SLOW_SHOWN = 3.0  # seconds

STYLE = """<style>
  .status { display: grid; grid-template-columns: 1fr 1fr; gap: .5em; margin: .25em .75em .75em }
  .status div { padding: .5em .7em; border-radius: .5em; background: #8888881f; font-size: .75em; opacity: .9 }
  .status b { display: block; font-size: 1.35em; font-weight: 500; font-variant-numeric: tabular-nums }
  .status .wide { grid-column: 1 / -1 }
  .status .good { background: #2fb34433 } .status .warning { background: #f59f0040 } .status .bad { background: #e0313166 }
  .hint { margin: 0 .85em .6em; font-size: .75em; opacity: .6 }
  :has(> div > .pad) { display: grid; grid-template-columns: repeat(3, 1fr) }
  :has(> div > .pad) > :not(:has(> button)) { grid-column: 1 / -1 }
  :has(> div > .pad) > :has(> button) { margin: 0 .25em; padding: 0 0 .5em }
  :has(> div > .pad) > div > button { height: 3em !important; padding: 0 }
</style>"""


class Viewer:
    def __init__(self, worlds: list[str], world: str):
        self.restart = threading.Event()
        self.paused = False
        self._direction = np.zeros(3)
        self._drive_until: float | None = None
        self._slow_until = 0.0
        self.start = (0.0, 0.0)
        self._placing = False
        # browsers open spare connections and drop them, and each one would print an error
        logging.getLogger("websockets.server").setLevel(logging.CRITICAL)
        self._server = viser.ViserServer(host="127.0.0.1", label="Go2 simulator", verbose=False)
        self._set_up_scene()
        self._set_up_panel(worlds, world)

    @property
    def world(self) -> str:
        return self._world.value

    def open(self) -> None:
        webbrowser.open(f"http://localhost:{self._server.get_port()}")

    def close(self) -> None:
        self._server.stop()

    def _set_up_scene(self) -> None:
        scene = self._server.scene
        scene.configure_fog(12, 40, color=BACKGROUND)
        scene.configure_environment_map("studio", environment_intensity=0.5)
        self._server.initial_camera.position, self._server.initial_camera.look_at = CAMERAS["Follow"]

    def _set_up_panel(self, worlds: list[str], world: str) -> None:
        gui = self._server.gui
        gui.configure_theme(dark_mode=False, show_logo=False, show_share_button=False, brand_color=ACCENT)
        gui.set_panel_label("Go2 simulator")
        gui.add_html(STYLE)
        self._status = gui.add_html("")
        self._world = gui.add_dropdown("World", worlds, initial_value=world)
        self._world.on_update(lambda _: self._restart_at((0.0, 0.0)))
        self._pause = gui.add_button("Pause", icon=viser.Icon.PLAYER_PAUSE)
        self._pause.on_click(lambda _: self._set_paused(not self.paused))
        gui.add_button("Restart", icon=viser.Icon.RELOAD, color="gray").on_click(lambda _: self.restart.set())
        gui.add_command("Pause or resume", hotkey="P").on_trigger(lambda _: self._set_paused(not self.paused))
        self._place = gui.add_button("Place robot", icon=viser.Icon.MAP_PIN, color="gray")
        self._place.on_click(lambda _: self._set_placing(not self._placing))
        self._server.scene.on_click()(self._place_robot)
        with gui.add_folder("Drive"):
            self._speed = gui.add_slider("Speed (m/s)", min=0.1, max=1.0, step=0.1, initial_value=0.5)
            gui.add_html('<div class="pad hint">Hold a button, or its key. If keys do nothing, click on the scene</div>')
            for name, key, icon, direction in DIRECTIONS:
                gui.add_button(key, icon=icon, color="gray").on_hold(
                    lambda _, direction=direction: self.drive(direction, BUTTON_HOLD))
                gui.add_command(name, hotkey=key, icon=icon).on_trigger(
                    lambda _, direction=direction: self.drive(direction, KEY_HOLD))
        with gui.add_folder("View"):
            # not a dropdown: it would keep the focus, and the driving keys would type in it
            self._camera = gui.add_button_group("Camera", list(CAMERAS))
            self._camera.on_click(lambda _: self._move_cameras())
            self._wall_height = gui.add_slider("Wall height (m)", min=0.2, max=2.7, step=0.1, initial_value=0.8)
            self._show_lidar = gui.add_checkbox("Lidar points", True)
            self._show_path = gui.add_checkbox("Path", True)

    def _move_cameras(self) -> None:
        if (view := CAMERAS[self._camera.value]) is None:
            return
        for camera in (self._server.initial_camera, *(client.camera for client in self._server.get_clients().values())):
            camera.position, camera.look_at = view

    def _set_paused(self, paused: bool) -> None:
        self.paused = paused
        self._pause.label = "Resume" if paused else "Pause"
        self._pause.icon = viser.Icon.PLAYER_PLAY if paused else viser.Icon.PLAYER_PAUSE

    def _set_placing(self, placing: bool) -> None:
        self._placing = placing
        self._place.label = "Click the floor (or here to cancel)" if placing else "Place robot"

    def _place_robot(self, click: viser.SceneClickEvent) -> None:
        if not self._placing or click.ray_direction[2] >= 0:
            return
        origin, direction = np.array(click.ray_origin), np.array(click.ray_direction)
        on_page = origin - direction * origin[2] / direction[2]
        x, y, _ = SO3(self._ground.wxyz).inverse() @ (on_page - self._ground.position)
        if self._robot.fits_at(x, y):
            self._set_placing(False)
            self._restart_at((float(x), float(y)))
        else:
            click.client.add_notification("No room here", "The robot would touch something. Pick another spot.",
                                          auto_close_seconds=4)

    def _restart_at(self, start: tuple[float, float]) -> None:
        self.start = start
        self.restart.set()

    def drive(self, direction: tuple[float, float, float], hold: float) -> None:
        """Walks in a direction, scaled by the chosen speed, for `hold` seconds."""
        self._direction = np.array(direction)
        self._drive_until = time.monotonic() + hold

    def moves(self) -> list[tuple[float, float, float]]:
        """The Move to follow now. One stop follows the last one; then other senders are left alone."""
        if self._drive_until is None:
            return []
        if time.monotonic() < self._drive_until:
            return [tuple(self._direction * self._speed.value)]
        self._drive_until = None
        return [(0.0, 0.0, 0.0)]

    def show(self, robot: Robot) -> None:
        """Replaces the scene with a new robot and its world."""
        self._set_paused(False)
        self._robot = robot
        scene, model = self._server.scene, robot.model
        with self._server.atomic():
            scene.remove_by_name("/world")
            # the world moves under the camera, so following the robot never fights with the user's mouse
            self._ground = scene.add_frame("/world", show_axes=False)
            scene.add_grid("/world/floor", infinite_grid=True, cell_size=0.5, section_size=1.0, fade_distance=40,
                           cell_color=(204, 207, 213), section_color=(192, 196, 203), plane_color=(214, 217, 222),
                           plane_opacity=1.0, shadow_opacity=0.5)
            self._lidar = scene.add_frame("/world/lidar", show_axes=False)
            self._bodies = [scene.add_frame(f"/world/{body}", show_axes=False) for body in range(model.nbody)]
            self._poses = np.full((model.nbody, 7), np.inf)
            self._boxes: list[tuple[viser.BoxHandle, float, float]] = []
            for geom in range(model.ngeom):
                self._add_geom(model, geom)
            self._cut_walls()
        self._center, self._turn = robot.data.qpos[:2].copy(), 0.0
        self._path = [robot.data.qpos[:2].copy()]
        self._cloud_count = 0

    def _add_geom(self, model: mujoco.MjModel, geom: int) -> None:
        # shortcut: capsules get flat ends and ellipsoids are not drawn, add them when a world needs them
        if model.geom_group[geom] >= 3:  # the simple shapes the robot collides with; MuJoCo hides them too
            return
        scene, shape = self._server.scene, mujoco.mjtGeom(model.geom_type[geom])
        name = f"/world/{model.geom_bodyid[geom]}/{geom}"
        material = model.geom_matid[geom]
        *color, opacity = model.geom_rgba[geom] if material < 0 else model.mat_rgba[material]
        position, size = model.geom_pos[geom].copy(), model.geom_size[geom].copy()
        look = {"color": tuple(color), "opacity": opacity if opacity < 1 else None, "wxyz": model.geom_quat[geom]}
        if shape == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            first_vertex, first_face = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
            scene.add_mesh_simple(
                name, model.mesh_vert[first_vertex:first_vertex + model.mesh_vertnum[mesh]],
                model.mesh_face[first_face:first_face + model.mesh_facenum[mesh]], position=position, **look)
        elif shape == mujoco.mjtGeom.mjGEOM_SPHERE:
            scene.add_icosphere(name, radius=size[0], position=position, **look)
        elif shape in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
            ends = size[0] if shape == mujoco.mjtGeom.mjGEOM_CAPSULE else 0
            scene.add_cylinder(name, radius=size[0], height=2 * (size[1] + ends), position=position, **look)
        elif shape == mujoco.mjtGeom.mjGEOM_BOX:
            box = scene.add_box(name, dimensions=tuple(2 * size), position=position, **look)
            # a tilted box cannot be cut by making it shorter
            if model.geom_bodyid[geom] == 0 and np.allclose(model.geom_quat[geom][1:3], 0):
                self._boxes.append((box, position[2] - size[2], position[2] + size[2]))

    def _cut_walls(self) -> None:
        """Draws the boxes only up to the chosen height, so that the rooms can be seen from above."""
        self._cut_height = self._wall_height.value
        for box, bottom, full_top in self._boxes:
            top = min(full_top, self._cut_height)
            box.visible = bottom < top
            if box.visible:
                box.position = (*box.position[:2], (bottom + top) / 2)
                box.dimensions = (*box.dimensions[:2], top - bottom)

    def update(self, robot: Robot) -> None:
        with self._server.atomic():
            # viser compares each value on its own, which costs more than sending it
            poses = np.hstack([robot.data.xpos, robot.data.xquat])
            for body in np.flatnonzero(np.abs(poses - self._poses).max(axis=1) > VISIBLE_CHANGE):
                self._poses[body] = poses[body]
                self._bodies[body].position, self._bodies[body].wxyz = poses[body, :3], poses[body, 3:]
            self._lidar.visible = self._show_lidar.value
            if self._wall_height.value != self._cut_height:
                self._cut_walls()
            self._update_path(robot)
            if self._camera.value != "Free":
                self._follow(robot)

    def _follow(self, robot: Robot) -> None:
        self._center += FOLLOW_SHARE * (robot.data.qpos[:2] - self._center)
        heading = robot.heading if self._camera.value == "Behind" else 0.0
        self._turn += FOLLOW_SHARE * math.remainder(heading - self._turn, math.tau)
        turn = SO3.from_z_radians(-self._turn)
        self._ground.wxyz, self._ground.position = turn.wxyz, -(turn @ np.array([*self._center, 0.0]))

    def _update_path(self, robot: Robot) -> None:
        position = robot.data.qpos[:2].copy()
        if np.linalg.norm(position - self._path[-1]) >= PATH_STEP:
            self._path = [*self._path[1 - MAX_PATH_POINTS:], position]
            points = np.pad(self._path, ((0, 0), (0, 1)), constant_values=0.015)
            self._server.scene.add_line_segments("/world/path", np.stack([points[:-1], points[1:]], axis=1),
                                                 colors=ACCENT, thickness=0.03, visible=self._show_path.value)
        if (path := self._server.scene.get_handle_by_name("/world/path")) is not None:
            path.visible = self._show_path.value

    def update_cloud(self, robot: Robot, points: np.ndarray) -> None:
        """Adds a lidar cloud to the last ones on the page."""
        in_lidar = np.stack([points["x"], points["y"], points["z"]], axis=1)
        in_lidar *= 1 - lidar.RANGE_OFFSET / np.linalg.norm(in_lidar, axis=1, keepdims=True)
        in_base = in_lidar @ lidar.ROTATION.T + lidar.POSITION
        in_world = in_base @ robot.data.xmat[robot.base].reshape(3, 3).T + robot.data.xpos[robot.base]
        colors = np.stack([np.interp(in_world[:, 2], [0, 0.6, 2.7], channel) for channel in HEIGHT_COLORS.T], axis=1)
        self._server.scene.add_point_cloud(
            f"/world/lidar/{self._cloud_count % CLOUDS_SHOWN}", in_world, colors.astype(np.uint8), point_size=0.01,
            point_shape="circle", point_shading="flat")
        self._cloud_count += 1

    def warn_slow(self) -> None:
        """Says for a few seconds that the simulation cannot keep up with real time."""
        self._slow_until = time.monotonic() + SLOW_SHOWN

    def update_status(self, robot: Robot, connected: bool, driver: str) -> None:
        if robot.fallen:
            state, look = "Fallen: press Restart", "bad"
        elif self.paused:
            state, look = "Paused", "warning"
        elif time.monotonic() < self._slow_until:
            state, look = "Slower than real time", "warning"
        else:
            state, look = "Running", "good"
        moving = robot.command.any()
        x, y = robot.data.qpos[:2]
        tiles = [
            ("Simulation", state, f"wide {look}"),
            ("ROS 2", "Connected" if connected else "Not connected", "good" if connected else ""),
            ("Driven by", driver if moving else "Nobody", ""),
            ("Speed", f"{robot.velocity()[0]:z.2f} m/s", ""),
            ("Position", f"{x:z.1f}, {y:z.1f} m", ""),
        ]
        self._status.content = '<div class="status">' + "".join(
            f'<div class="{look}">{name}<b>{value}</b></div>' for name, value, look in tiles) + "</div>"
