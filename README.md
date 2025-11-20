# Forensic-fingerprint-analysis-
"""
fingerprint_forensics.py
Simple forensic-style fingerprint analysis pipeline:
- preprocess
- enhance with Gabor filters
- binarize + skeletonize
- extract minutiae (ridge endings & bifurcations)
- basic matching

Author: ChatGPT (example/demo code)
"""

import cv2
import numpy as np
from skimage.morphology import skeletonize
from skimage.filters import threshold_otsu
from scipy import ndimage as ndi
from sklearn.neighbors import KDTree
import math
import matplotlib.pyplot as plt

# ------------------------
# Utilities & Preprocess
# ------------------------
def read_image_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")
    return img

def preprocess(img, clahe_clip=2.0, clahe_tile=(8,8)):
    # Resize moderately (optional)
    h, w = img.shape
    scale = 512.0 / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)

    # CLAHE to improve contrast
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=clahe_tile)
    img_eq = clahe.apply(img)

    # Smooth a bit to reduce noise
    img_blur = cv2.GaussianBlur(img_eq, (3,3), 0.5)

    return img_blur

# ------------------------
# Gabor Enhancement
# ------------------------
def gabor_enhance(img, frequencies=[0.1, 0.12, 0.14], thetas=None):
    if thetas is None:
        thetas = np.linspace(0, np.pi, 8, endpoint=False)

    accum = np.zeros_like(img, dtype=np.float32)
    img_f = img.astype(np.float32) / 255.0

    for freq in frequencies:
        for theta in thetas:
            kernel = make_gabor_kernel(ksize=31, sigma=4.0, theta=theta, lambd=1.0/(freq+1e-9), gamma=0.5)
            filtered = cv2.filter2D(img_f, -1, kernel)
            accum = np.maximum(accum, filtered)

    # scale to 0-255
    accum = (accum - accum.min()) / (accum.max() - accum.min() + 1e-9)
    return (accum * 255).astype(np.uint8)

def make_gabor_kernel(ksize=31, sigma=4.0, theta=0, lambd=10.0, gamma=0.5, psi=0):
    """Create a Gabor kernel (float32) compatible with cv2.filter2D"""
    half = ksize // 2
    y, x = np.meshgrid(range(-half, half+1), range(-half, half+1))
    # rotate
    x_theta = x * np.cos(theta) + y * np.sin(theta)
    y_theta = -x * np.sin(theta) + y * np.cos(theta)
    gb = np.exp(-0.5 * (x_theta**2 + (gamma**2) * y_theta**2) / (sigma**2)) * np.cos(2.0 * np.pi * x_theta / lambd + psi)
    return gb.astype(np.float32)

# ------------------------
# Binarize + Thinning
# ------------------------
def binarize(img):
    # Otsu thresholding on enhanced image
    t = threshold_otsu(img)
    bw = img > t
    return bw.astype(np.uint8)  # 0/1

def thin_binary(bw):
    # skeletonize expects boolean with foreground True
    sk = skeletonize(bw == 1)
    return (sk.astype(np.uint8))

# ------------------------
# Minutiae extraction
# ------------------------
def compute_minutiae(skel):
    """
    Finds ridge endings and bifurcations on a skeletonized binary image.
    Returns a list of minutiae dicts: {'pt':(x,y), 'type':'ending'/'bifurcation', 'angle':angle_in_degrees}
    """
    minutiae = []
    # neighborhood kernel to count neighbors
    neigh_kernel = np.array([[1,1,1],[1,10,1],[1,1,1]])
    padded = np.pad(skel, ((1,1),(1,1)), mode='constant', constant_values=0)
    h, w = padded.shape

    for y in range(1, h-1):
        for x in range(1, w-1):
            if padded[y,x] == 1:
                window = padded[y-1:y+2, x-1:x+2]
                count = np.sum(window) - 1  # exclude center
                # endpoint = 1 neighbor, bifurcation >2 neighbors
                if count == 1:
                    # compute orientation angle: the direction of the neighbor
                    angle = neighbor_direction(window)
                    minutiae.append({'pt':(x-1, y-1), 'type':'ending', 'angle':angle})
                elif count >= 3:
                    angle = local_bifurcation_angle(window)
                    minutiae.append({'pt':(x-1, y-1), 'type':'bifurcation', 'angle':angle})

    return minutiae

def neighbor_direction(window):
    # window is 3x3 with center at (1,1). find neighbor position and compute angle
    coords = [(0,1),(0,0),(1,0),(2,0),(2,1),(2,2),(1,2),(0,2)]  # neighbor order clockwise starting up
    for idx, (cx, cy) in enumerate(coords):
        if window[cy, cx] == 1:
            # convert to vector relative to center
            dx = cx - 1
            dy = 1 - cy  # invert y for mathematical angle (up is positive)
            angle = math.degrees(math.atan2(dy, dx))
            return angle % 360
    return 0.0

def local_bifurcation_angle(window):
    # crude: calculate principal directions of the three neighbor pixels
    ys, xs = np.where(window == 1)
    # exclude center
    pts = []
    for (r,c) in zip(ys, xs):
        if not (r==1 and c==1):
            pts.append((c-1, 1-r))
    if len(pts) == 0:
        return 0.0
    # compute average angle of vectors
    angles = [math.atan2(v[1], v[0]) for v in pts]
    mean_angle = math.degrees(math.atan2(sum(math.sin(a) for a in angles), sum(math.cos(a) for a in angles)))
    return mean_angle % 360

# ------------------------
# Matching minutiae sets
# ------------------------
def match_minutiae(min1, min2, dist_thresh=15, angle_thresh=20, min_matches=10):
    """
    A simple matching routine:
    - Use KDTree on points from min2
    - For each minutia in min1, find nearest neighbor in min2 within dist_thresh and angle close within angle_thresh
    - Then attempt to find the best alignment using RANSAC-like voting (translation + rotation)
    Returns number of matched pairs and a basic similarity score.
    """
    if len(min1) == 0 or len(min2) == 0:
        return {'matches':[], 'score':0.0}

    pts2 = np.array([m['pt'] for m in min2])
    angles2 = np.array([m['angle'] for m in min2])
    types2 = np.array([m['type'] for m in min2])

    tree = KDTree(pts2)

    candidate_pairs = []
    for m in min1:
        p = np.array(m['pt'])
        dist, idx = tree.query([p], k=1)
        if dist[0,0] <= dist_thresh:
            j = idx[0,0]
            # angle difference (circular)
            a1 = m['angle']
            a2 = angles2[j]
            da = min(abs(a1 - a2), 360 - abs(a1 - a2))
            if da <= angle_thresh and m['type'] == types2[j]:
                candidate_pairs.append((tuple(m['pt']), tuple(min2[j]['pt'])))

    # If very few candidate pairs, low score
    if len(candidate_pairs) < 3:
        score = len(candidate_pairs) / max(1, (len(min1) + len(min2))/2)
        return {'matches':candidate_pairs, 'score':score}

    # Simple RANSAC-style: compute translation vectors between pairs and pick the most common vector
    translations = {}
    for (p1, p2) in candidate_pairs:
        t = (p2[0]-p1[0], p2[1]-p1[1])
        # bin translation
        bin_t = (int(round(t[0]/3.0))*3, int(round(t[1]/3.0))*3)
        translations[bin_t] = translations.get(bin_t, 0) + 1

    best_t, best_votes = max(translations.items(), key=lambda kv: kv[1])

    # count inliers (pairs consistent with best_t)
    inliers = []
    for (p1,p2) in candidate_pairs:
        t = (p2[0]-p1[0], p2[1]-p1[1])
        if abs(t[0] - best_t[0]) <= 6 and abs(t[1] - best_t[1]) <= 6:
            inliers.append((p1,p2))

    # final score: normalized inlier count
    denom = max(1, (len(min1)+len(min2))/2)
    score = len(inliers)/denom

    return {'matches':inliers, 'score':score}

# ------------------------
# Visualization helpers
# ------------------------
def plot_steps(original, enhanced, bw, skel, minutiae, title=""):
    fig, axes = plt.subplots(1,5, figsize=(18,4))
    axes[0].imshow(original, cmap='gray'); axes[0].set_title("Original"); axes[0].axis('off')
    axes[1].imshow(enhanced, cmap='gray'); axes[1].set_title("Enhanced (Gabor mix)"); axes[1].axis('off')
    axes[2].imshow(bw, cmap='gray'); axes[2].set_title("Binarized"); axes[2].axis('off')
    axes[3].imshow(skel, cmap='gray'); axes[3].set_title("Skeleton"); axes[3].axis('off')
    axes[4].imshow(skel, cmap='gray'); axes[4].set_title("Minutiae"); axes[4].axis('off')
    for m in minutiae:
        x,y = m['pt']
        if m['type']=='ending':
            axes[4].plot(x,y,'ro',markersize=4)
        else:
            axes[4].plot(x,y,'bx',markersize=4)
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

# ------------------------
# Example pipeline runner
# ------------------------
def analyze_fingerprint(path, visualize=True):
    orig = read_image_gray(path)
    prep = preprocess(orig)
    enhanced = gabor_enhance(prep)
    bw = binarize(enhanced)
    skel = thin_binary(bw)
    minutiae = compute_minutiae(skel)
    if visualize:
        plot_steps(orig, enhanced, bw, skel, minutiae, title=path)
    return {
        'original': orig,
        'enhanced': enhanced,
        'binary': bw,
        'skeleton': skel,
        'minutiae': minutiae
    }

# ------------------------
# If run as script: demo matching
# ------------------------
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python fingerprint_forensics.py probe.png candidate.png")
        sys.exit(1)

    probe_path = sys.argv[1]
    cand_path = sys.argv[2]

    print("Analyzing probe...")
    p = analyze_fingerprint(probe_path, visualize=False)
    print(f"Probe minutiae: {len(p['minutiae'])}")

    print("Analyzing candidate...")
    c = analyze_fingerprint(cand_path, visualize=False)
    print(f"Candidate minutiae: {len(c['minutiae'])}")

    result = match_minutiae(p['minutiae'], c['minutiae'], dist_thresh=20, angle_thresh=25)
    print(f"Matched pairs: {len(result['matches'])}, similarity score: {result['score']:.3f}")

    # visualize matches overlay
    # create RGB overlay of probe skeleton and candidate skeleton shifted by best translation
    # (simple display of matched points)
    import matplotlib.pyplot as plt
    sk_p = p['skeleton']
    sk_c = c['skeleton']
    plt.figure(figsize=(8,8))
    plt.imshow(p['original'], cmap='gray')
    for (a,b) in result['matches']:
        plt.plot(a[0], a[1], 'ro')    # probe point
        plt.plot(b[0], b[1], 'gx')    # candidate point
        plt.plot([a[0], b[0]], [a[1], b[1]], 'y-', linewidth=0.5)
    plt.title(f"Matches: {len(result['matches'])}, score {result['score']:.3f}")
    plt.axis('off')
    plt.show()
