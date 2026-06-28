import glob
import cv2
import traceback
from pathlib import Path
from backend.app.services.inference_service import InferenceService

imgs = glob.glob('debug_outputs/**/*.jpg', recursive=True)
if not imgs:
    raise SystemExit('No JPEG sample found')
img = imgs[0]
frame = cv2.imread(img)
print('img', img)
print('shape', None if frame is None else frame.shape)
service = InferenceService.get_instance()
if not service.is_ready():
    candidates = [Path('models/final_model.pt'), Path('models/best_model.keras'), Path('optimized_model/rppg_optimized_torchscript.pt'), Path('models/best_model.pt')]
    for c in candidates:
        if c.exists():
            print('Loading model', c)
            try:
                service.load_model(str(c))
                print('loaded', c)
                break
            except Exception as e:
                print('load failed', c, e)
    print('ready', service.is_ready())

try:
    res = service.predict(frame, session_id='test', frame_index=0)
    print('result keys', res.keys())
    print('debug keys', res['debug'].keys())
    print('heart_rate', res.get('heart_rate'))
except Exception:
    traceback.print_exc()
