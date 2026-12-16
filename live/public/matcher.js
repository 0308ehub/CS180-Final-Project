const SIZE = 128;
const ROW_BYTES = SIZE / 8;
const PIXELS = SIZE * SIZE;

const REVERSE = Uint8Array.from({ length: 256 }, (_, value) =>
  parseInt(value.toString(2).padStart(8, '0').split('').reverse().join(''), 2),
);
const BIT_COUNT = Uint8Array.from(
  { length: 256 },
  (_, value) => value.toString(2).split('1').length - 1,
);

export function unpackBits(packed) {
  const bits = new Uint8Array(PIXELS);
  for (let index = 0; index < PIXELS; index += 1) {
    bits[index] = packed[index >> 3] & (128 >> (index & 7)) ? 1 : 0;
  }
  return bits;
}

export function packBits(unpacked) {
  const packed = new Uint8Array(Math.ceil(unpacked.length / 8));
  for (let index = 0; index < unpacked.length; index += 1) {
    if (unpacked[index]) packed[index >> 3] |= 128 >> (index & 7);
  }
  return packed;
}

export function flip(packed) {
  const mirrored = new Uint8Array(packed.length);
  for (let row = 0; row < SIZE; row += 1) {
    for (let column = 0; column < ROW_BYTES; column += 1) {
      mirrored[row * ROW_BYTES + column] =
        REVERSE[packed[row * ROW_BYTES + ROW_BYTES - 1 - column]];
    }
  }
  return mirrored;
}

export function iou(a, b) {
  let intersection = 0;
  let union = 0;
  for (let index = 0; index < a.length; index += 1) {
    intersection += BIT_COUNT[a[index] & b[index]];
    union += BIT_COUNT[a[index] | b[index]];
  }
  return union ? intersection / union : 0;
}

function packedAnimal(animal) {
  if (!animal.packed) {
    const bytes = typeof animal.bits === 'string'
      ? Uint8Array.from(atob(animal.bits), character => character.charCodeAt(0))
      : animal.bits;
    animal.packed = packBits(unpackBits(bytes));
  }
  return animal.packed;
}

export function rank(query, animals) {
  return animals
    .map(animal => {
      const normal = packedAnimal(animal);
      const mirrored = animal.flipped || (animal.flipped = flip(normal));
      const normalScore = iou(query, normal);
      const mirroredScore = iou(query, mirrored);
      return {
        animal,
        score: Math.max(normalScore, mirroredScore),
        mirror: mirroredScore > normalScore,
      };
    })
    .sort((a, b) => b.score - a.score);
}

export function createDamper() {
  let previous = null;
  return results => {
    if (!results.length) return results;
    const leader = results[0];
    const old = results.find(result => result.animal.id === previous);
    if (old && results.indexOf(old) < 3 && leader.score - old.score < 0.02) {
      previous = old.animal.id;
      return [old, ...results.filter(result => result !== old)];
    }
    previous = leader.animal.id;
    return results;
  };
}
