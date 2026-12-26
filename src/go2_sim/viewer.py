"""The page in the browser: shows the robot, its world and what the lidar sees, and drives the robot by hand."""

import logging
import threading
import time
import webbrowser

import mujoco
import numpy as np
import viser

from go2_sim import lidar
from go2_sim.robot import Robot

BACKGROUND = (20, 20, 20)  # viser's own in dark mode; the fog must match it
ACCENT = (56, 132, 255)
CUT_HEIGHT = 0.8  # walls are drawn up to here, so that the rooms can be seen from above
CLOUDS_SHOWN = 12
HEIGHT_COLORS = np.array([[52, 66, 120], [0, 190, 255], [150, 255, 200]])  # lidar points at 0, 0.6 and 2.7 m
FOLLOW_SHARE = 0.08  # part of the distance to the robot covered in each frame, to hide the sway of its steps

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

STYLE = """<style>
  .status { display: grid; grid-template-columns: 1fr 1fr; gap: .5em; margin: .25em .75em .75em }
  .status div { padding: .5em .7em; border-radius: .5em; background: #ffffff0d; font-size: .75em; opacity: .9 }
  .status b { display: block; font-size: 1.35em; font-weight: 500; font-variant-numeric: tabular-nums }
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
        self._server.initial_camera.position = (-2.0, -1.7, 3.0)
        self._server.initial_camera.look_at = (0.4, 0.0, 0.2)

    def _set_up_panel(self, worlds: list[str], world: str) -> None:
        gui = self._server.gui
        gui.configure_theme(dark_mode=True, show_logo=False, show_share_button=False, brand_color=ACCENT)
        gui.set_panel_label("Go2 simulator")
        gui.add_html(STYLE)
        self._status = gui.add_html("")
        self._world = gui.add_dropdown("World", worlds, initial_value=world)
        self._world.on_update(lambda _: self.restart.set())
        self._pause = gui.add_button("Pause", icon=viser.Icon.PLAYER_PAUSE)
        self._pause.on_click(lambda _: self._set_paused(not self.paused))
        gui.add_button("Restart", icon=viser.Icon.RELOAD, color="gray").on_click(lambda _: self.restart.set())
        with gui.add_folder("Drive"):
            self._speed = gui.add_slider("Speed (m/s)", min=0.1, max=1.0, step=0.1, initial_value=0.5)
            gui.add_html('<div class="pad hint">Hold a button, or its key on the keyboard</div>')
            for name, key, icon, direction in DIRECTIONS:
                gui.add_button(key, icon=icon, color="gray").on_hold(
                    lambda _, direction=direction: self.drive(direction, BUTTON_HOLD))
                gui.add_command(name, hotkey=key, icon=icon).on_trigger(
                    lambda _, direction=direction: self.drive(direction, KEY_HOLD))
        with gui.add_folder("View"):
            self._follow = gui.add_checkbox("Follow robot", True)
            self._show_lidar = gui.add_checkbox("Lidar points", True)

    def _set_paused(self, paused: bool) -> None:
        self.paused = paused
        self._pause.label = "Resume" if paused else "Pause"
        self._pause.icon = viser.Icon.PLAYER_PLAY if paused else viser.Icon.PLAYER_PAUSE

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
        scene, model = self._server.scene, robot.model
        with self._server.atomic():
            scene.remove_by_name("/world")
            # the world moves under the camera, so following the robot never fights with the user's mouse
            self._ground = scene.add_frame("/world", show_axes=False)
            scene.add_grid("/world/floor", infinite_grid=True, cell_size=0.5, section_size=1.0, fade_distance=40,
                           cell_color=(42, 42, 46), section_color=(58, 58, 64), plane_color=(28, 28, 31),
                           plane_opacity=1.0, shadow_opacity=0.5)
            self._lidar = scene.add_frame("/world/lidar", show_axes=False)
            self._bodies = [scene.add_frame(f"/world/{body}", show_axes=False) for body in range(model.nbody)]
            for geom in range(model.ngeom):
                self._add_geom(model, geom)
        self._cloud_count = 0

    def _add_geom(self, model: mujoco.MjModel, geom: int) -> None:
        # shortcut: draws boxes and meshes only, add other shapes when a world uses them
        name = f"/world/{model.geom_bodyid[geom]}/{geom}"
        material = model.geom_matid[geom]
        *color, opacity = model.geom_rgba[geom] if material < 0 else model.mat_rgba[material]
        position, size = model.geom_pos[geom].copy(), model.geom_size[geom].copy()
        look = {"color": tuple(color), "opacity": opacity if opacity < 1 else None, "wxyz": model.geom_quat[geom]}
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            first_vertex, first_face = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
            self._server.scene.add_mesh_simple(
                name, model.mesh_vert[first_vertex:first_vertex + model.mesh_vertnum[mesh]],
                model.mesh_face[first_face:first_face + model.mesh_facenum[mesh]], position=position, **look)
        elif model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX and model.geom_bodyid[geom] == 0:
            bottom, top = position[2] - size[2], min(position[2] + size[2], CUT_HEIGHT)
            if bottom < top:
                position[2], size[2] = (bottom + top) / 2, (top - bottom) / 2
                self._server.scene.add_box(name, dimensions=tuple(2 * size), position=position, **look)

    def update(self, robot: Robot) -> None:
        with self._server.atomic():
            for body, frame in enumerate(self._bodies):
                frame.position, frame.wxyz = robot.data.xpos[body], robot.data.xquat[body]
            self._lidar.visible = self._show_lidar.value
            if self._follow.value:
                target = np.array([-robot.data.qpos[0], -robot.data.qpos[1], 0.0])
                self._ground.position = self._ground.position + FOLLOW_SHARE * (target - self._ground.position)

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

    def update_status(self, robot: Robot) -> None:
        forward, _, turn = robot.velocity()
        x, y = robot.data.qpos[:2]
        command = " / ".join(f"{speed:z.1f}" for speed in robot.command) if robot.command.any() else "none"
        tiles = {"Speed": f"{forward:z.2f} m/s", "Turn": f"{turn:z.2f} rad/s", "Position": f"{x:z.1f}, {y:z.1f} m",
                 "Move x / y / turn": command}
        self._status.content = '<div class="status">' + "".join(
            f"<div>{name}<b>{value}</b></div>" for name, value in tiles.items()) + "</div>"
