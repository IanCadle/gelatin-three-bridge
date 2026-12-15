// Typeface JSON Font & FontLoader compatible with Three.js r187 `three/addons/loaders/FontLoader.js`.
import { ShapePath } from '../../math.mjs';
import { DefaultLoadingManager } from '../../textures.mjs';

function createPath(char, scale, offsetX, offsetY, data) {
  const glyph = data.glyphs?.[char] ?? data.glyphs?.['?'];
  if (!glyph) return { offsetX: 0, path: null };

  const path = new ShapePath();
  if (glyph.o) {
    const outline = glyph._cachedOutline ?? (glyph._cachedOutline = glyph.o.split(' '));
    for (let i = 0, l = outline.length; i < l;) {
      const action = outline[i++];
      switch (action) {
        case 'm': {
          const x = Number(outline[i++]) * scale + offsetX;
          const y = Number(outline[i++]) * scale + offsetY;
          path.moveTo(x, y);
          break;
        }
        case 'l': {
          const x = Number(outline[i++]) * scale + offsetX;
          const y = Number(outline[i++]) * scale + offsetY;
          path.lineTo(x, y);
          break;
        }
        case 'q': {
          const cpx = Number(outline[i++]) * scale + offsetX;
          const cpy = Number(outline[i++]) * scale + offsetY;
          const cpx1 = Number(outline[i++]) * scale + offsetX;
          const cpy1 = Number(outline[i++]) * scale + offsetY;
          path.quadraticCurveTo(cpx1, cpy1, cpx, cpy);
          break;
        }
        case 'b': {
          const cpx = Number(outline[i++]) * scale + offsetX;
          const cpy = Number(outline[i++]) * scale + offsetY;
          const cpx1 = Number(outline[i++]) * scale + offsetX;
          const cpy1 = Number(outline[i++]) * scale + offsetY;
          const cpx2 = Number(outline[i++]) * scale + offsetX;
          const cpy2 = Number(outline[i++]) * scale + offsetY;
          path.bezierCurveTo(cpx1, cpy1, cpx2, cpy2, cpx, cpy);
          break;
        }
        default:
          break;
      }
    }
  }
  return { offsetX: (glyph.ha ?? 0) * scale, path };
}

export class Font {
  constructor(data) {
    this.isFont = true;
    this.type = 'Font';
    this.data = data ?? { glyphs: {}, resolution: 1000, boundingBox: { yMin: 0, yMax: 1000 }, underlineThickness: 50 };
  }

  generateShapes(text, size = 100) {
    const data = this.data;
    const chars = Array.from(String(text));
    const scale = size / (data.resolution || 1000);
    const bbox = data.boundingBox ?? { yMin: 0, yMax: data.resolution || 1000 };
    const lineHeight = ((bbox.yMax - bbox.yMin) + (data.underlineThickness ?? 50)) * scale;

    const shapes = [];
    let offsetX = 0;
    let offsetY = 0;

    for (let i = 0; i < chars.length; i++) {
      const ch = chars[i];
      if (ch === '\n') {
        offsetX = 0;
        offsetY -= lineHeight;
      } else {
        const ret = createPath(ch, scale, offsetX, offsetY, data);
        offsetX += ret.offsetX;
        if (ret.path) {
          const s = ret.path.toShapes();
          for (let j = 0; j < s.length; j++) shapes.push(s[j]);
        }
      }
    }
    return shapes;
  }
}

export class FontLoader {
  constructor(manager = DefaultLoadingManager) {
    this.manager = manager;
    this.path = '';
    this.crossOrigin = 'anonymous';
  }

  setPath(path) { this.path = path; return this; }
  setCrossOrigin(v) { this.crossOrigin = v; return this; }

  load(url, onLoad, _onProgress, onError) {
    const full = this.manager.resolveURL(this.path + url);
    this.manager.itemStart(full);
    fetch(full)
      .then((res) => {
        if (!res.ok) throw new Error(`FontLoader: HTTP ${res.status} for ${full}`);
        return res.json();
      })
      .then((json) => {
        const font = this.parse(json);
        onLoad?.(font);
        this.manager.itemEnd(full);
      })
      .catch((err) => {
        onError?.(err);
        this.manager.itemError(full);
        this.manager.itemEnd(full);
      });
  }

  loadAsync(url, onProgress) {
    return new Promise((res, rej) => this.load(url, res, onProgress, rej));
  }

  parse(json) {
    return new Font(typeof json === 'string' ? JSON.parse(json) : json);
  }
}
