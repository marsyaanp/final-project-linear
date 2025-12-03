# app.py
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(layout="wide", page_title="2D Matrix Transformations")

st.title("2D Matrix Transformations — Translation, Scaling, Rotation, Shearing, Reflection")
st.write("Interaktif: ubah parameter transformasi dan lihat hasilnya pada bentuk 2D.")

# --- Helpers ---
def homogenous(points):
    """Convert Nx2 points to Nx3 homogeneous coordinates"""
    pts = np.hstack([points, np.ones((points.shape[0],1))])
    return pts

def from_homogeneous(hpts):
    """Convert Nx3 homogeneous back to Nx2"""
    return hpts[:, :2] / hpts[:, 2][:, None]

def translation_matrix(tx, ty):
    return np.array([[1, 0, tx],
                     [0, 1, ty],
                     [0, 0, 1]])

def scaling_matrix(sx, sy):
    return np.array([[sx, 0, 0],
                     [0, sy, 0],
                     [0,  0, 1]])

def rotation_matrix(theta_deg):
    theta = np.deg2rad(theta_deg)
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0],
                     [s,  c, 0],
                     [0,  0, 1]])

def shearing_matrix(shx, shy):
    # shx: shear in x direction (proportional to y), shy: shear in y direction (proportional to x)
    return np.array([[1, shx, 0],
                     [shy, 1, 0],
                     [0,  0, 1]])

def reflection_matrix(axis):
    # axis: 'x', 'y', 'origin', 'y=x', 'y=-x'
    if axis == 'x':
        return np.array([[1, 0, 0],
                         [0,-1, 0],
                         [0, 0, 1]])
    if axis == 'y':
        return np.array([[-1,0, 0],
                         [0, 1, 0],
                         [0, 0, 1]])
    if axis == 'origin':
        return np.array([[-1,0,0],
                         [0,-1,0],
                         [0, 0,1]])
    if axis == 'y=x':
        return np.array([[0,1,0],
                         [1,0,0],
                         [0,0,1]])
    if axis == 'y=-x':
        return np.array([[0,-1,0],
                         [-1,0,0],
                         [0,0,1]])
    # fallback
    return np.eye(3)

# --- Sidebar inputs ---
st.sidebar.header("Shape & View")
shape_choice = st.sidebar.selectbox("Pilih shape", ["Square", "Triangle", "Rectangle", "Custom (pentagon)"])
stroke_width = st.sidebar.slider("Garis (px)", 1, 4, 2)

st.sidebar.header("Transformations (urutan berlaku dari atas ke bawah)")
# Translation
with st.sidebar.expander("Translation", expanded=True):
    tx = st.number_input("tx (shift x)", value=0.0, step=0.5, format="%.2f")
    ty = st.number_input("ty (shift y)", value=0.0, step=0.5, format="%.2f")
    enable_t = st.checkbox("Apply Translation", True)

# Scaling
with st.sidebar.expander("Scaling", expanded=False):
    sx = st.number_input("sx", value=1.0, step=0.1, format="%.2f")
    sy = st.number_input("sy", value=1.0, step=0.1, format="%.2f")
    about_center = st.checkbox("Scale about shape center (instead of origin)", value=True)
    enable_s = st.checkbox("Apply Scaling", True)

# Rotation
with st.sidebar.expander("Rotation", expanded=False):
    angle = st.slider("Angle (degrees)", -360, 360, 0)
    rotate_about_center = st.checkbox("Rotate about shape center (instead of origin)", value=True)
    enable_r = st.checkbox("Apply Rotation", True)

# Shearing
with st.sidebar.expander("Shearing", expanded=False):
    shx = st.number_input("shx (x shear by y)", value=0.0, step=0.1, format="%.2f")
    shy = st.number_input("shy (y shear by x)", value=0.0, step=0.1, format="%.2f")
    enable_sh = st.checkbox("Apply Shearing", False)

# Reflection
with st.sidebar.expander("Reflection", expanded=False):
    refl_axis = st.selectbox("Reflection axis", ["None","x","y","origin","y=x","y=-x"])
    enable_refl = st.checkbox("Apply Reflection", False if refl_axis=="None" else True)

st.sidebar.markdown("---")
st.sidebar.write("Reset transforms: tekan tombol Reset di kanan halaman jika perlu.")

# --- Prepare shape points ---
if shape_choice == "Square":
    pts = np.array([[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]])  # closed poly
elif shape_choice == "Triangle":
    pts = np.array([[0,1],[-1,-1],[1,-1],[0,1]])
elif shape_choice == "Rectangle":
    pts = np.array([[-2,-1],[2,-1],[2,1],[-2,1],[-2,-1]])
else:  # custom pentagon
    pts = np.array([[0,1.5],[-1,0.5],[-0.6,-1],[0.6,-1],[1,0.5],[0,1.5]])

# center of shape
center = pts[:-1].mean(axis=0)  # exclude repeated last point

# Build total transform matrix (3x3)
T = np.eye(3)

# Translation
if enable_t:
    T_t = translation_matrix(tx, ty)
    T = T_t @ T

# Scaling (about center optional)
if enable_s:
    if about_center:
        # translate to origin, scale, translate back
        to_center = translation_matrix(-center[0], -center[1])
        back = translation_matrix(center[0], center[1])
        T_s = back @ scaling_matrix(sx, sy) @ to_center
    else:
        T_s = scaling_matrix(sx, sy)
    T = T_s @ T

# Rotation (about center optional)
if enable_r:
    if rotate_about_center:
        to_center = translation_matrix(-center[0], -center[1])
        back = translation_matrix(center[0], center[1])
        T_r = back @ rotation_matrix(angle) @ to_center
    else:
        T_r = rotation_matrix(angle)
    T = T_r @ T

# Shearing
if enable_sh:
    T_sh = shearing_matrix(shx, shy)
    T = T_sh @ T

# Reflection
if enable_refl and refl_axis != "None":
    T_rf = reflection_matrix(refl_axis)
    T = T_rf @ T

# Apply transform
hpts = homogenous(pts)
transformed_h = (T @ hpts.T).T
pts_transformed = from_homogeneous(transformed_h)

# --- Layout display ---
col1, col2 = st.columns([1,1])

with col1:
    st.subheader("Original shape")
    fig1, ax1 = plt.subplots(figsize=(5,5))
    ax1.plot(pts[:,0], pts[:,1], marker='o', linewidth=stroke_width)
    ax1.axhline(0, linewidth=0.5)
    ax1.axvline(0, linewidth=0.5)
    ax1.set_aspect('equal', 'box')
    # autoscale
    all_pts = np.vstack([pts, pts_transformed])
    padding = 1.0
    xmin, xmax = all_pts[:,0].min()-padding, all_pts[:,0].max()+padding
    ymin, ymax = all_pts[:,1].min()-padding, all_pts[:,1].max()+padding
    ax1.set_xlim(xmin, xmax)
    ax1.set_ylim(ymin, ymax)
    ax1.grid(True, linestyle='--', alpha=0.4)
    st.pyplot(fig1)

with col2:
    st.subheader("Transformed shape")
    fig2, ax2 = plt.subplots(figsize=(5,5))
    ax2.plot(pts_transformed[:,0], pts_transformed[:,1], marker='o', linewidth=stroke_width)
    # also draw original faint for comparison
    ax2.plot(pts[:,0], pts[:,1], marker='o', linewidth=1, alpha=0.25)
    ax2.axhline(0, linewidth=0.5)
    ax2.axvline(0, linewidth=0.5)
    ax2.set_aspect('equal', 'box')
    ax2.set_xlim(xmin, xmax)
    ax2.set_ylim(ymin, ymax)
    ax2.grid(True, linestyle='--', alpha=0.4)
    st.pyplot(fig2)

st.markdown("---")
st.subheader("Matrix and Coordinates")

colA, colB = st.columns(2)
with colA:
    st.write("**Total 3x3 Transformation Matrix (homogeneous)**")
    st.write(np.round(T, 4))

with colB:
    st.write("**Original points (x, y)**")
    st.write(np.round(pts, 4))
    st.write("**Transformed points (x, y)**")
    st.write(np.round(pts_transformed, 4))

st.markdown("---")
st.write("### Notes & Tips")
st.write("""
- Transformasi diimplementasikan menggunakan koordinat homogen (3x3 matrices).  
- Urutan transformasi penting: kami membangun *total matrix* dengan mengalikan matrix transformasi sesuai urutan aktif (translation -> scale -> rotate -> shear -> reflection).  
- Centroid digunakan bila opsi \"about center\" dicentang, sehingga scale/rotation terjadi relatif terhadap pusat bentuk bukan origin.
""")

st.caption("Simpan file ini sebagai app.py, push ke GitHub, lalu deploy di Streamlit Community Cloud (new app -> connect repo -> pilih app.py).")
