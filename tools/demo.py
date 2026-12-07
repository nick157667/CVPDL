"""Run the README cat demo and report timing / GPU memory."""
import sys, time, torch
sys.path.insert(0, '.')
from models import build_insid3
from utils.visualization import visualize_prediction_segmentation as visualize

size = sys.argv[1] if len(sys.argv) > 1 else 'large'
model = build_insid3(model_size=size)
model.eval()
ref_img, ref_mask, tgt = "assets/ref_cat_image.jpg", "assets/ref_cat_mask.png", "assets/target_cat_image.jpg"
for i in range(3):
    torch.cuda.synchronize(); t = time.time()
    model.set_reference(ref_img, ref_mask); model.set_target(tgt)
    pred = model.segment()
    torch.cuda.synchronize(); print(f'run {i}: {1000*(time.time()-t):.0f} ms, fg ratio {pred.float().mean():.3f}')
print(f'peak GPU mem {torch.cuda.max_memory_allocated()/2**30:.2f} GiB')
visualize(ref_img, ref_mask, tgt, pred, f'outputs/demo/target_cat_pred_{size}.png')
