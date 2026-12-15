// A packed pixel is on when its corresponding high-to-low bit is set.
const unpack = text => Uint8Array.from(atob(text), c => c.charCodeAt(0));
const bits = Uint8Array.from({length: 256}, (_, n) => n.toString(2).split('1').length-1);
const reverse = Uint8Array.from({length: 256}, (_, n) =>
    parseInt(n.toString(2).padStart(8, '0').split('').reverse().join(''), 2));
function iou(a, b) {
    let intersection = 0, union = 0;
    for (let i=0; i<a.length; i++) {
        intersection += bits[a[i] & b[i]];
        union += bits[a[i] | b[i]];
    }
    return intersection / union;
}
const animals = library.animals.map(record => {
    const normal = unpack(record.bits);
    const flip = normal.map((_, i) => reverse[normal[i ^ 15]]);
    return {...record, normal, flip};
});
function rank(query) {
    return animals.map(animal => {
        const a = iou(query, animal.normal), b = iou(query, animal.flip);
        return {animal, score: Math.max(a,b), mirror: b>a};
    }).sort((a,b) => b.score-a.score);
}
const get = id => document.getElementById(id);
const slider = get('frame');
const ctx = get('overlap').getContext('2d');
function showMatch(frame) {
    slider.value = frame;
    get('stamp').textContent = (frame/library.fps).toFixed(1)+' s';
    get('capture').style.backgroundPosition = (frame%10)*100/9+'% '+Math.floor(frame/10)*100/14+'%';
    const query = unpack(library.queries[frame]);
    ctx.clearRect(0,0,128,128);
    const photo = get('animal');
    photo.hidden = !query.length;
    if (!query.length) {
        get('winner').textContent = 'No mask';
        get('score').textContent = '—';
        return;
    }
    const {animal, score, mirror} = rank(query)[0];
    const match = mirror ? animal.flip : animal.normal;
    const pixels = ctx.createImageData(128,128);
    for (let i=0; i<16384; i++) {
        const bit = 128 >> (i%8);
        const hand = query[i>>3] & bit;
        const wild = match[i>>3] & bit;
        if (hand || wild) pixels.data.set(hand && wild ? [247,244,233,255] :
            hand ? [255,120,72,255] : [142,210,168,255], 4*i);
    }
    ctx.putImageData(pixels,0,0);
    photo.src = 'lab/'+animal.photo;
    photo.alt = animal.species+' from '+animal.source;
    photo.style.transform = mirror ? 'scaleX(-1)' : '';
    get('winner').textContent = animal.species.replaceAll('|',' / ');
    get('score').textContent = (score*100).toFixed(1)+'%';
}
slider.addEventListener('input', () => showMatch(+slider.value));
for (const button of document.querySelectorAll('[data-frame]'))
    button.onclick = () => showMatch(+button.dataset.frame);
showMatch(+slider.value);
