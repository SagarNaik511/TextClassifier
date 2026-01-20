from tensorflow import keras
import cv2
import numpy as np
import os

# Load model
model = keras.models.load_model("handwriting_model.h5")


def deskew(img):
	# img: binary image with foreground=255, background=0
	m = cv2.moments(img)
	if abs(m['mu02']) < 1e-2:
		return img
	skew = m['mu11'] / m['mu02']
	h, w = img.shape
	M = np.float32([[1, skew, -0.5 * w * skew], [0, 1, 0]])
	img = cv2.warpAffine(img, M, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
	return img


def center_extent(img, size=(28, 28)):
	# Resize to fit in a box while keeping aspect ratio, then pad to `size` and center with centroid
	h, w = img.shape
	# target inner size (we'll use 20x20 like typical MNIST center)
	target = 20
	if w > h:
		new_w = target
		new_h = int(round(h * (target / w)))
	else:
		new_h = target
		new_w = int(round(w * (target / h)))
	if new_w <= 0: new_w = 1
	if new_h <= 0: new_h = 1
	resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

	# place in center of 28x28
	canvas = np.zeros(size, dtype=np.uint8)
	x = (size[1] - new_w) // 2
	y = (size[0] - new_h) // 2
	canvas[y:y+new_h, x:x+new_w] = resized

	# shift so center of mass is at center
	cy, cx = ndimage_center_of_mass(canvas)
	if np.isnan(cx) or np.isnan(cy):
		return canvas
	dx = int(np.round(size[1] / 2.0 - cx))
	dy = int(np.round(size[0] / 2.0 - cy))
	M = np.float32([[1, 0, dx], [0, 1, dy]])
	shifted = cv2.warpAffine(canvas, M, (size[1], size[0]), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
	return shifted


def ndimage_center_of_mass(img):
	# compute centroid similar to scipy.ndimage.center_of_mass but avoid extra dependency
	moments = cv2.moments(img)
	if moments['m00'] == 0:
		return (np.nan, np.nan)
	cx = moments['m10'] / moments['m00']
	cy = moments['m01'] / moments['m00']
	return (cy, cx)


def preprocess(path):
	img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
	if img is None:
		raise FileNotFoundError(f"Could not load image: {path}")

	# Reduce noise
	img = cv2.GaussianBlur(img, (5, 5), 0)

	# Adaptive threshold (foreground white)
	img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
								cv2.THRESH_BINARY_INV, 11, 2)

	# Morphological open to remove small noise and close to join strokes
	kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
	img = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
	img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)

	# Find largest contour and crop
	contours, _ = cv2.findContours(img.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
	if contours:
		c = max(contours, key=cv2.contourArea)
		x, y, w, h = cv2.boundingRect(c)
		padding = int(max(w, h) * 0.2)
		x1 = max(0, x - padding)
		y1 = max(0, y - padding)
		x2 = min(img.shape[1], x + w + padding)
		y2 = min(img.shape[0], y + h + padding)
		img = img[y1:y2, x1:x2]

	# Deskew
	img = deskew(img)

	# Normalize stroke width: use dilation then erosion to unify (closing)
	k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
	img = cv2.dilate(img, k2, iterations=1)
	img = cv2.erode(img, k2, iterations=1)

	# Fit into 28x28 and center
	img = center_extent(img, size=(28, 28))

	return img


if __name__ == '__main__':
	from tensorflow import keras as _keras  # already imported but keep local reference
	# avoid importing scipy; implement small helper
	try:
		from scipy import ndimage  # optional
	except Exception:
		ndimage = None

	image_path = os.path.join('images', 'testimage2.jpg')
	processed = preprocess(image_path)

	# save processed image for inspection
	os.makedirs('images', exist_ok=True)
	cv2.imwrite(os.path.join('images', 'processed.png'), processed)

	# Prepare input for network: normalize to 0-1 and shape (1,28,28)
	x = processed.astype('float32') / 255.0
	x = x.reshape(1, 28, 28)

	preds = model.predict(x)
	top3 = preds[0].argsort()[-3:][::-1]
	for i in top3:
		print(f"Digit {i}: {preds[0][i]*100:.2f}%")
	print(f"Final predicted digit: {int(top3[0])}")

