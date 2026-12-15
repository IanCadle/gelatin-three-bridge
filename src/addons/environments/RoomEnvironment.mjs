// Three.js RoomEnvironment studio scene for PMREMGenerator.fromScene().
import { BackSide } from '../../constants.mjs';
import { BoxGeometry } from '../../geometry.mjs';
import { MeshBasicMaterial, MeshStandardMaterial } from '../../materials.mjs';
import { Color } from '../../math.mjs';
import { Mesh, PointLight, Scene } from '../../scene-graph.mjs';

export class RoomEnvironment extends Scene {
  constructor() {
    super();
    this.name = 'RoomEnvironment';
    const geometry = new BoxGeometry(1, 1, 1);

    const roomMat = new MeshStandardMaterial({ side: BackSide, roughness: 0.9, metalness: 0 });
    const room = new Mesh(geometry, roomMat);
    room.position.set(-0.757, 13.219, 0.717);
    room.scale.set(31.713, 28.305, 28.591);
    this.add(room);

    const mainLight = new PointLight(0xffffff, 900, 28, 2);
    mainLight.position.set(0.418, 16.199, 0.3);
    this.add(mainLight);

    const lightConfigs = [
      { color: 0xffffff, intensity: 17, pos: [-16.116, 14.37, 8.208], scale: [0.1, 2.428, 2.739] },
      { color: 0xff0000, intensity: 17, pos: [-16.109, 18.021, -8.207], scale: [0.1, 2.425, 2.751] },
      { color: 0x00ff00, intensity: 17, pos: [14.904, 12.198, -1.832], scale: [0.15, 4.265, 6.331] },
      { color: 0xffffff, intensity: 43, pos: [-0.462, 8.89, 14.52], scale: [4.38, 5.441, 0.088] },
      { color: 0xffffff, intensity: 20, pos: [3.235, 11.486, -12.541], scale: [2.5, 2.0, 0.1] },
      { color: 0xffffff, intensity: 100, pos: [0.0, 20.0, 0.0], scale: [1.0, 0.1, 1.0] },
    ];
    for (let i = 0; i < lightConfigs.length; i++) {
      const cfg = lightConfigs[i];
      const mat = new MeshBasicMaterial({ color: new Color(cfg.color).multiplyScalar(cfg.intensity) });
      const panel = new Mesh(geometry, mat);
      panel.name = `AreaLight_${i + 1}`;
      panel.position.set(cfg.pos[0], cfg.pos[1], cfg.pos[2]);
      panel.scale.set(cfg.scale[0], cfg.scale[1], cfg.scale[2]);
      this.add(panel);
    }
  }
  dispose() {}
}
