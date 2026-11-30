// Runs CLIP in the visitor's browser, away from the page. The photo never leaves the device.
import { AutoProcessor, CLIPVisionModelWithProjection, RawImage } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';

const ID = 'Xenova/clip-vit-base-patch16', revision = '342fdf2f67aded64d138ff074745fb4a5d2bba5f';
let ready = null;

function load() {
  if (!ready) {
    const progress_callback = p => { if (p.status === 'progress' && /\.onnx$/.test(p.file)) postMessage({ loading: p.loaded / p.total }); };
    ready = Promise.all([
      AutoProcessor.from_pretrained(ID, { revision }),
      CLIPVisionModelWithProjection.from_pretrained(ID, { revision, dtype: 'q8', device: 'wasm', progress_callback })
    ]).catch(error => { ready = null; throw error; });
  }
  return ready;
}

onmessage = async ({ data: { turn, file } }) => {
  let step = 'model';
  try {
    const [processor, model] = await load();
    step = 'photo';
    postMessage({ turn, searching: true });
    const image = await RawImage.fromBlob(file);
    step = 'search';
    const { image_embeds } = await model(await processor(image));
    const length = Math.hypot(...image_embeds.data);
    postMessage({ turn, vector: Float32Array.from(image_embeds.data, x => x / length) });
  } catch (error) {
    postMessage({ turn, failed: step });
  }
};
