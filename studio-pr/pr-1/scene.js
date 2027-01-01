// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// The 3D view: the boat afloat at a heel, its float, and where one may go.

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { toCreasedNormals } from "three/addons/utils/BufferGeometryUtils.js";
import { $ } from "./page.js";

const HULL_COLOR = 0xe8eaea;
const WATER_COLOR = 0x2f7f9f;
const CLEAR_COLOR = 0xc0392b;
// Edges sharper than this are drawn as edges [rad].
const CREASE = Math.PI / 5;
// In lengths of the boat: how wide the water is, and how big the mark at the
// center of gravity.
const WATER_SIZE = 3;
const MARK_SIZE = 0.012;

const viewer = $("viewer");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
viewer.prepend(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(32, 1, 0.01, 1000);
camera.up.set(0, 0, 1);
const controls = new OrbitControls(camera, renderer.domElement);
controls.addEventListener("change", draw);

scene.add(new THREE.HemisphereLight(0xffffff, 0x5a6a72, 2));
const sun = new THREE.DirectionalLight(0xffffff, 2);
sun.position.set(3, -5, 8);
scene.add(sun);

// Everything in the boat's axes goes in it; it heels.
const boat = new THREE.Group();
boat.matrixAutoUpdate = false;
scene.add(boat);
const parts = { hull: null, float: null, cells: null, room: null };

const water = new THREE.Mesh(
  new THREE.CircleGeometry(1, 64),
  new THREE.MeshBasicMaterial({
    color: WATER_COLOR,
    transparent: true,
    opacity: 0.45,
    side: THREE.DoubleSide,
    depthWrite: false,
  }),
);
scene.add(water);

// Seen through the hull.
const gravity = new THREE.Mesh(
  new THREE.SphereGeometry(1, 16, 12),
  new THREE.MeshBasicMaterial({ color: 0x111111, depthTest: false, transparent: true }),
);
gravity.renderOrder = 1;
boat.add(gravity);

let length = 1;
const center = new THREE.Vector3();
let attitude = { heel: 0, trim: 0, draft: 0 };

const themeColor = (name) =>
  new THREE.Color(getComputedStyle(document.documentElement).getPropertyValue(name).trim());

let drawing = 0;
export function draw() {
  drawing ||= requestAnimationFrame(() => {
    drawing = 0;
    renderer.render(scene, camera);
  });
}

function resize() {
  const { clientWidth, clientHeight } = viewer;
  if (!clientWidth || !clientHeight) return;
  renderer.setSize(clientWidth, clientHeight);
  camera.aspect = clientWidth / clientHeight;
  camera.updateProjectionMatrix();
  draw();
}
new ResizeObserver(resize).observe(viewer);

function paint() {
  scene.background = themeColor("--stage");
  parts.float?.material.color.copy(themeColor("--float"));
  draw();
}
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", paint);
paint();

function put(name, object) {
  if (parts[name]) {
    boat.remove(parts[name]);
    parts[name].traverse((part) => {
      part.geometry?.dispose();
      part.material?.dispose();
    });
  }
  parts[name] = object;
  if (object) boat.add(object);
  draw();
}

function solid({ vertices, faces }, color) {
  const drawn = new THREE.BufferGeometry();
  drawn.setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3));
  drawn.setIndex(faces);
  const material = new THREE.MeshStandardMaterial({ color, roughness: 0.7, side: THREE.DoubleSide });
  return new THREE.Mesh(toCreasedNormals(drawn, CREASE), material);
}

// Show a hull, and look at it again from its quarter if asked.
export function showHull(surface, lookAgain) {
  const hull = solid(surface, HULL_COLOR);
  hull.geometry.computeBoundingBox();
  const box = hull.geometry.boundingBox;
  const size = box.getSize(new THREE.Vector3());
  length = Math.max(size.x, size.y, size.z);
  box.getCenter(center);
  put("hull", hull);
  water.scale.setScalar(length * WATER_SIZE);
  gravity.scale.setScalar(length * MARK_SIZE);
  if (lookAgain) {
    controls.target.set(0, 0, 0);
    camera.position.set(0.95, -1.5, 0.75).multiplyScalar(length);
    controls.update();
  }
  setAttitude(attitude);
}

export const showFloat = (surface) =>
  put("float", surface && solid(surface, themeColor("--float")));

// The cells filled so far, while a float is looked for.
export function showCells(found) {
  if (!found) return put("cells", null);
  const { cell, cells } = found;
  const count = cells.length / 3;
  const made = new THREE.InstancedMesh(
    new THREE.BoxGeometry(cell, cell, cell),
    new THREE.MeshStandardMaterial({ color: themeColor("--float"), transparent: true, opacity: 0.6 }),
    count,
  );
  const place = new THREE.Matrix4();
  for (let index = 0; index < count; index++) {
    place.makeTranslation(...cells.slice(3 * index, 3 * index + 3));
    made.setMatrixAt(index, place);
  }
  put("cells", made);
}

function outline({ low, high }, color) {
  const size = high.map((value, axis) => value - low[axis]);
  if (!size.every((side) => side > 0)) return null;
  const edges = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(...size)),
    new THREE.LineBasicMaterial({ color }),
  );
  edges.position.set(...high.map((value, axis) => (value + low[axis]) / 2));
  return edges;
}

// Where a float may go, in its color, and where it may not, in red.
export function showRoom(buoyancy) {
  if (!buoyancy) return put("room", null);
  const room = new THREE.Group();
  const boxes = [
    outline(buoyancy, themeColor("--float")),
    ...(buoyancy.keep_clear ?? []).map((box) => outline(box, CLEAR_COLOR)),
  ];
  room.add(...boxes.filter(Boolean));
  put("room", room);
}

export function showGravity(position) {
  gravity.position.set(...position);
  draw();
}

// Heel and trim [°], and height of the water along up [m]: as Attitude does in
// hydrostatic.flotation.
export function setAttitude(to) {
  attitude = to;
  const heel = THREE.MathUtils.degToRad(to.heel);
  const trim = THREE.MathUtils.degToRad(to.trim);
  const [sh, ch, st, ct] = [Math.sin(heel), Math.cos(heel), Math.sin(trim), Math.cos(trim)];
  const turn = new THREE.Matrix4().set(
    ...[ct, -st * sh, -st * ch, 0],
    ...[0, ch, -sh, 0],
    ...[st, ct * sh, ct * ch, 0],
    ...[0, 0, 0, 1],
  );
  const middle = center.clone().applyMatrix4(turn);
  boat.matrix.makeTranslation(-middle.x, -middle.y, -to.draft).multiply(turn);
  boat.matrixWorldNeedsUpdate = true;
  draw();
}
