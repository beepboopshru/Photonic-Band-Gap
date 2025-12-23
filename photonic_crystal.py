import numpy as np
import scipy.linalg as la
from scipy.special import j1

def get_lattice_vectors(lattice_type, a):
    """
    Returns the primitive lattice vectors (a1, a2) and the unit cell area.
    """
    if lattice_type == 'Square':
        a1 = np.array([a, 0])
        a2 = np.array([0, a])
        uc_area = a**2
    elif lattice_type == 'Triangular':
        a1 = np.array([a * np.sqrt(3)/2, -a/2])
        a2 = np.array([a * np.sqrt(3)/2, a/2])
        # Note: Often defined as (a,0) and (a/2, a*sqrt(3)/2). Let's use the standard symmetric one or the (a,0) one?
        # Let's use the standard representation where |a1|=|a2|=a.
        # a1 = (a, 0), a2 = (a/2, a*sqrt(3)/2) is more common for standard plots.
        a1 = np.array([a, 0])
        a2 = np.array([a/2, a * np.sqrt(3)/2])
        uc_area = a**2 * np.sqrt(3) / 2
    else:
        raise ValueError("Invalid lattice type")
    
    return a1, a2, uc_area

def get_reciprocal_vectors(a1, a2):
    """
    Returns reciprocal lattice vectors (b1, b2).
    b1 = 2*pi * R_90(a2) / (a1 . R_90(a2))
    """
    # 2D cross product equivalent to determimant
    area = a1[0]*a2[1] - a1[1]*a2[0]
    
    # R_90(v) = (-y, x)
    b1 = 2 * np.pi * np.array([a2[1], -a2[0]]) / area
    b2 = 2 * np.pi * np.array([-a1[1], a1[0]]) / area
    
    return b1, b2

def generate_g_vectors(b1, b2, N_G):
    """
    Generates a list of G vectors sorted by magnitude.
    Returns G (Nx2 array) and integers n1, n2.
    """
    # Simply generate a grid and sort
    # Heuristic: if we want N_G vectors, we scan range -M to M
    M = int(np.sqrt(N_G)) + 2
    g_list = []
    
    for i in range(-M, M+1):
        for j in range(-M, M+1):
            G = i * b1 + j * b2
            g_list.append((np.dot(G, G), G))
            
    # Sort by magnitude squared
    g_list.sort(key=lambda x: x[0])
    
    # Take first N_G
    G_vectors = np.array([x[1] for x in g_list[:N_G]])
    return G_vectors

def epsilon_inverse_fourier(G_vectors, r_cyl, uc_area, eps_cyl, eps_bg):
    """
    Calculates the Fourier matrix of 1/epsilon(r).
    Returns a matrix eta where eta[i, j] = FT(1/eps)(G_i - G_j).
    """
    N = len(G_vectors)
    eta_matrix = np.zeros((N, N), dtype=complex)
    
    # Filling factor
    f = (np.pi * r_cyl**2) / uc_area
    
    inv_eps_cyl = 1.0 / eps_cyl
    inv_eps_bg = 1.0 / eps_bg
    delta_inv = inv_eps_cyl - inv_eps_bg
    
    for i in range(N):
        for j in range(N):
            G_diff = G_vectors[i] - G_vectors[j]
            G_mag = np.linalg.norm(G_diff)
            
            if G_mag < 1e-6:
                # G_diff = 0 term
                val = f * inv_eps_cyl + (1 - f) * inv_eps_bg
            else:
                # G_diff != 0 term
                # FT of circle: 2 * f * J1(G*r)/(G*r)
                val = delta_inv * 2 * f * j1(G_mag * r_cyl) / (G_mag * r_cyl)
                
            eta_matrix[i, j] = val
            
    return eta_matrix

def solve_pwe(lattice_type, r_cyl, a, eps_cyl, eps_bg, N_G, k_point, polarization):
    """
    Solves the PWE eigenvalue problem for a specific k-point.
    polarization: 'TE' or 'TM'
    Returns sorted eigenfrequencies (omega*a / 2*pi*c).
    """
    a1, a2, uc_area = get_lattice_vectors(lattice_type, a)
    b1, b2 = get_reciprocal_vectors(a1, a2)
    G_vectors = generate_g_vectors(b1, b2, N_G)
    
    # Eta matrix (Inverse Epsilon)
    # Note: recomputing this for every k is inefficient if N_G is large,
    # but for typical demo N_G (~100-200), it's fast enough.
    # We can optimize by passing it in.
    eta = epsilon_inverse_fourier(G_vectors, r_cyl, uc_area, eps_cyl, eps_bg)
    
    N = len(G_vectors)
    Matrix = np.zeros((N, N), dtype=complex)
    
    # k_vector for this point
    kx, ky = k_point
    
    if polarization == 'TM':
        # E || z (Cylinders along z)
        # Equation: sum_{G'} |k+G'|^2 eta(G-G') E_{G'} = (w/c)^2 E_G
        # This is a generalized problem A x = lambda x ? No, standard.
        # Wait, the form I derived: sum eta(G-G') |k+G'|^2 E_G' = (w/c)^2 E_G
        # Let K_sq_matrix be diag(|k+G|^2)
        # Matrix = eta @ K_sq
        # Actually standard PWE for TM using E-field usually solves:
        # sum_{G'} (k+G)*(k+G') * eta(G-G') ? No that's TE.
        
        # Consistent formulation using Ho et al. (1990):
        # TM (E-pol): Matrix_GG' = (k+G)^2 * eta(G-G') ? 
        # Actually, let's look at the operator order.
        # (1/eps) * (-Laplacian) E = lambda E
        # Operator A = (1/eps), B = -Laplacian = |k+G|^2
        # We want eigenvalues of A*B.
        # In discrete basis: M_ij = sum_l eta(G_i - G_l) * delta_lj * |k+G_l|^2
        # So M_ij = eta(G_i - G_j) * |k + G_j|^2
        
        for i in range(N):
            for j in range(N):
                k_plus_Gj_sq = np.linalg.norm([kx + G_vectors[j, 0], ky + G_vectors[j, 1]])**2
                Matrix[i, j] = eta[i, j] * k_plus_Gj_sq
                
    elif polarization == 'TE':
        # H || z
        # Equation: sum_{G'} eta(G-G') (k+G).(k+G') H_{G'} = (w/c)^2 H_G
        for i in range(N):
            for j in range(N):
                k_plus_Gi = np.array([kx + G_vectors[i, 0], ky + G_vectors[i, 1]])
                k_plus_Gj = np.array([kx + G_vectors[j, 0], ky + G_vectors[j, 1]])
                dot_prod = np.dot(k_plus_Gi, k_plus_Gj)
                Matrix[i, j] = eta[i, j] * dot_prod

    # Solve eigenvalues
    # Since Matrix is not necessarily Hermitian due to the asymmetric construction (A*B),
    # but the operator is Hermitian.
    # Ideally should map to Generalized Hermitian: B^1/2 A B^1/2 ?
    # Standard eig usually handles it but might return complex noise.
    # Let's clean up if possible.
    # TM: M = eta * K^2.
    # TE: M_ij = eta_ij * (k+Gi).(k+Gj)
    
    eigenvalues = la.eigvals(Matrix)
    
    # Filter real parts and sort
    # (w/c)^2 positive
    eigenvalues = np.sort(np.real(eigenvalues))
    
    # Convert to normalized frequency: w*a / (2*pi*c) = sqrt(eig) * a / (2*pi)
    freqs = np.sqrt(np.maximum(eigenvalues, 0)) * a / (2 * np.pi)
    
    return freqs

def get_k_path(lattice_type, a, points_per_segment=30):
    """
    Generates k-points for the IBZ boundary.
    Square: Gamma -> X -> M -> Gamma
    Triangular: Gamma -> M -> K -> Gamma
    """
    k_points = []
    x_axis = [] # For plotting
    
    # Reciprocal vectors
    a1, a2, _ = get_lattice_vectors(lattice_type, a)
    b1, b2 = get_reciprocal_vectors(a1, a2)
    
    # Symmetry points
    Gamma = np.array([0, 0])
    
    if lattice_type == 'Square':
        # b1 = (2pi/a, 0), b2 = (0, 2pi/a)
        X = 0.5 * b1
        M = 0.5 * b1 + 0.5 * b2
        nodes = [('Gamma', Gamma), ('X', X), ('M', M), ('Gamma', Gamma)]
        
    elif lattice_type == 'Triangular':
        # b1 = (2pi/a, -2pi/(a*sqrt(3))), b2 = (0, 4pi/(a*sqrt(3))) ?
        # Wait, let's use the actual b1, b2 calculated
        # a1 = (a, 0), a2 = (a/2, a*sqrt(3)/2)
        # Reciprocal calculated by code will be correct.
        
        # Standard IBZ points for triangular:
        # M is midpoint of a side of hexagon
        # K is corner of hexagon
        
        # M = 0.5 * b2  (or similar depending on orientation)
        # K = (b1 + 2*b2) / 3 ?
        # Let's define geometrically in k-space.
        
        # If a is x-aligned:
        # b1 is y-aligned? No, b1 perp to a2.
        # b1 = (2pi/a, -2pi/(a*sqrt3))
        # b2 = (0, 4pi/(a*sqrt3))
        
        # M point (center of rect face): (0, 2pi/(a*sqrt3)) = 0.5 * b2
        # K point (corner): (2pi/3a, 2pi/(a*sqrt3))??
        # Usually M = 0.5 * b1 (or just 0.5 * b2)
        # K = (b1 - b2) / 3 ?
        
        # Let's stick to standard literature definitions relative to reciprocal basis:
        # M = 0.5 * b1
        # K = (1/3)*b1 + (1/3)*b2
        
        M_point = 0.5 * b2 # This is usually one M point
        K_point = (1.0/3.0) * b1 + (1.0/3.0) * b2
        
        # For our specific basis:
        # a1=(a,0), a2=(0.5a, 0.866a)
        # b1 ~ (1, -0.577), b2 ~ (0, 1.15)
        
        # Let's explicitly calculate standard Cartesian coords for M and K to be safe
        # K is distance 4pi/(3a) from Gamma? 
        # M is distance 2pi/(a*sqrt(3))?
        
        # Let's rely on the Combinations.
        # M = 0.5 * b2
        # K = (b1 + b2) / 3 ?? No, 
        # Standard: K = (b1 + b2) * 1/3? Not necessarily.
        
        # Correct for triangular (hexagonal BZ):
        # Gamma: (0,0)
        # M: (0, 2pi / (sqrt(3)a) )
        # K: (2pi/3a, 2pi / (sqrt(3)a) ) 
        
        ky_M = 2 * np.pi / (a * np.sqrt(3))
        kx_K = 2 * np.pi / (3 * a)
        
        M = np.array([0, ky_M])
        K = np.array([kx_K, ky_M])
        
        nodes = [('Gamma', Gamma), ('M', M), ('K', K), ('Gamma', Gamma)]
        
    distance = 0
    current_idx = 0
    
    labels = []
    label_locs = []
    
    for i in range(len(nodes) - 1):
        start_node = nodes[i]
        end_node = nodes[i+1]
        p1 = start_node[1]
        p2 = end_node[1]
        
        labels.append(start_node[0])
        label_locs.append(distance)
        
        segment_len = np.linalg.norm(p2 - p1)
        segment_points = int(points_per_segment)
        
        for j in range(segment_points):
            t = j / segment_points
            k = p1 + t * (p2 - p1)
            k_points.append(k)
            x_axis.append(distance + t * segment_len)
            
        distance += segment_len
        
    labels.append(nodes[-1][0])
    label_locs.append(distance)
    k_points.append(nodes[-1][1]) # Add final point
    x_axis.append(distance)
    
    return np.array(k_points), np.array(x_axis), labels, label_locs

def find_band_gaps(te_bands=None, tm_bands=None, num_bands=10):
    """
    Finds gaps in the band structure.
    bands shape: (num_k, num_bands)
    Returns a list of (min, max) gap tuples.
    """
    
    # We need to find ranges [E_top, E_bot] where NO bands exist.
    # If we have both TE and TM, we look for overlap of gaps (Complete Gap).
    # If only one, just that one.
    
    def get_gaps_for_pol(bands):
        # Flattened min/max for each band index
        # For range i: Max of band i, Min of band i+1
        gaps = []
        if bands is None: 
            return []
            
        num_b = bands.shape[1]
        for i in range(num_b - 1):
            max_lower = np.max(bands[:, i])
            min_upper = np.min(bands[:, i+1])
            
            if min_upper > max_lower:
                gaps.append((max_lower, min_upper))
        return gaps

    te_gaps = get_gaps_for_pol(te_bands)
    tm_gaps = get_gaps_for_pol(tm_bands)
    
    # If we want complete gaps, we intersect
    if te_bands is not None and tm_bands is not None:
        complete_gaps = []
        # Primitive logic: Check all pairs or just merge intervals?
        # A valid frequency f exists in gap if valid in TE gap AND valid in TM gap.
        
        # Let's iterate through TE gaps and check overlap with TM gaps
        for te_g in te_gaps:
            for tm_g in tm_gaps:
                overlap_min = max(te_g[0], tm_g[0])
                overlap_max = min(te_g[1], tm_g[1])
                
                if overlap_max > overlap_min:
                    complete_gaps.append((overlap_min, overlap_max))
        return complete_gaps
    elif te_bands is not None:
        return te_gaps
    elif tm_bands is not None:
        return tm_gaps
    return []

if __name__ == "__main__":
    # Test case
    a = 1.0
    r = 0.2 * a
    eps_cyl = 11.56 # Silicon ~3.4^2
    eps_bg = 1.0
    
    k_pts, _, _, _ = get_k_path('Square', a, 10)
    
    freqs = []
    print("Running PWE Test...")
    for k in k_pts:
        f = solve_pwe('Square', r, a, eps_cyl, eps_bg, 100, k, 'TM')
        freqs.append(f[:6])
    
    freqs = np.array(freqs)
    print("Calculated frequencies shape:", freqs.shape)
    gaps = find_band_gaps(tm_bands=freqs)
    print("Found TM Gaps:", gaps)
