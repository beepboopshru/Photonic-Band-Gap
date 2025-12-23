import numpy as np
import cmath

def get_kz(n, w_c, ky):
    """
    Calculates z-component of wavevector kr = sqrt((n*w/c)^2 - ky^2).
    w_c is omega/c = 2*pi/lambda.
    Returns complex kz.
    """
    # k0 = w/c
    # k = n * k0
    # kz^2 = k^2 - ky^2
    val = (n * w_c)**2 - ky**2
    return np.sqrt(val + 0j) # Ensure complex outcome

def get_interface_matrix(kz1, kz2, pol='TE', n1=None, n2=None):
    """
    Returns the interface matrix I_12 for interface between layer 1 and 2.
    Relates [E1+, E1-] to [E2+, E2-].
    """
    # Fresnel coefficients
    # TE: r = (kz1 - kz2) / (kz1 + kz2)
    # TM: r = (eps2*kz1 - eps1*kz2) / (eps2*kz1 + eps1*kz2) -> (n2^2 kz1 - n1^2 kz2) / ...
    
    if pol == 'TE':
        r = (kz1 - kz2) / (kz1 + kz2)
        t = 2 * kz1 / (kz1 + kz2)
    else: # TM
        # Note: Check definition of kz used here. 
        # r_TM = (n2^2 kz1 - n1^2 kz2) / (n2^2 kz1 + n1^2 kz2)
        r = (n2**2 * kz1 - n1**2 * kz2) / (n2**2 * kz1 + n1**2 * kz2)
        # t is more complex for TM regarding E-field scaling, usually handled by 1/t factor in matrix
        # Matrix form M_12 = (1/t) [[1, r], [r, 1]] works for relevant field components
        t = 2 * n1 * n2 * kz1 / (n2**2 * kz1 + n1**2 * kz2) # This might be t_H?
        # Let's stick to simple matrix def:
        # 1/t * [[1, r], [r, 1]]
        # Use r calculated above.
        # Transmission coefficient t derived from 1+r = t (if same media scaling) or continuity.
        # For TM, continuity of H and E_tangential.
        # Let's calculate t from r: t = 1 + r (for E_parallel? No)
        # For simplicity in this project (as prompt implies TE or normal), let's implement standard r for TM
        # and t = (1+r) * correction? 
        # Actually, let's just use the matrix form directly purely on r:
        # M = (1/t) ... 
        # Let's derive t from r consistent with the matrix. 
        # M12 * [t, 0] = [1, r] (incident 1). 
        # So M12 = [[1/t, r/t], [r/t, 1/t]]
        t = 1.0 # placeholder if we computed matrix directly?
        pass

    # For general matrix construction M_12 = 1/t * [[1, r], [r, 1]]
    # This matrix maps Right-traveling waves? 
    # [E1+, E1-]^T = M [E2+, E2-]^T
    
    mat = (1/t) * np.array([
        [1, r],
        [r, 1]
    ], dtype=complex)
    
    return mat

def get_propagation_matrix(kz, d):
    """
    Returns propagation matrix P for layer of thickness d.
    Phase phi = kz * d.
    M = [[exp(-i phi), 0], [0, exp(i phi)]] (if relating x to x+d)
    """
    phi = kz * d
    mat = np.array([
        [np.exp(-1j * phi), 0],
        [0, np.exp(1j * phi)]
    ], dtype=complex)
    return mat

def calculate_dispersion(n1, d1, n2, d2, w_range_normalized, theta_inc_deg=0):
    """
    Calculates Bloch wavevector K and Gap status for a frequency range.
    w_range_normalized: omega * a / (2*pi*c) = a / lambda
    theta_inc_deg: Incidence angle in Layer 1 (Medium n1?) or Ext medium?
                   Let's assume incidence in Medium n1 for bloch calc.
    """
    a = d1 + d2
    # w_c = w/c
    # Normalized freq F = w * a / (2*pi*c)
    # w/c = F * 2*pi / a
    
    K_real = []
    in_gap = []
    
    # Pre-calc Angle (Snell's law invariant: n sin theta = ky * c/w)
    # n1 sin(theta1) = n_eff_transverse
    # ky = (w/c) * n1 * sin(theta1)
    # ky depends on w.
    
    # Constant angle of incidence implies ky varies with w?
    # Usually we fix ky (conserved momentum) or fixed angle?
    # "Incidence angle" usually implies fixed angle in input medium.
    
    theta = np.deg2rad(theta_inc_deg)
    
    for F in w_range_normalized:
        w_c = F * (2 * np.pi) / a
        
        # Calculate ky from incidence in n1
        ky = n1 * w_c * np.sin(theta)
        
        kz1 = get_kz(n1, w_c, ky)
        kz2 = get_kz(n2, w_c, ky)
        
        # Matrices
        # Unit cell: Prop 1 -> Interface 1-2 -> Prop 2 -> Interface 2-1 (wrap around? No)
        # Unit cell definition: Start at z=0 (boundary 2|1).
        # Layer 1 (d1) -> Interface 1|2 -> Layer 2 (d2) -> Interface 2|1
        
        # Interface 1->2
        r12 = (kz1 - kz2) / (kz1 + kz2)
        t12 = 2 * kz1 / (kz1 + kz2)
        I12 = (1/t12) * np.array([[1, r12], [r12, 1]], dtype=complex)
        
        # Interface 2->1
        r21 = (kz2 - kz1) / (kz2 + kz1) # = -r12
        t21 = 2 * kz2 / (kz2 + kz1)
        I21 = (1/t21) * np.array([[1, r21], [r21, 1]], dtype=complex)
        
        # Propagation
        P1 = get_propagation_matrix(kz1, d1)
        P2 = get_propagation_matrix(kz2, d2)
        
        # Total M_cell relating fields at z=0 to z=a
        # Order: Apply P1, then I12, then P2, then I21 ?
        # Be careful with matrix multiplication order (left multiplies later ops)
        # [E_out] = M [E_in]
        # Fields at End (z=a) = I21 * P2 * I12 * P1 * Fields at Start (z=0 inside n1)
        # Wait, if start is in n1, end is in n1 (next cell).
        # So: Step 1: Propagate through d1 (P1). State is now at 1-2 boundary (1 side).
        # Step 2: Cross 1-2 (I12). State is now at 1-2 boundary (2 side).
        # Step 3: Propagate through d2 (P2). State is now at 2-1 boundary (2 side).
        # Step 4: Cross 2-1 (I21). State is now in Medium 1 of next cell.
        
        M_cell = I21 @ P2 @ I12 @ P1
        
        # Trace
        trace = np.trace(M_cell)
        cos_Kd = trace / 2.0
        
        # Check Gap
        gap = False
        if abs(cos_Kd) > 1.0 + 1e-9: # Tolerance
            gap = True
            K = np.pi / a # Just edge (real part)
            # Or complex?
        else:
            K = np.arccos(np.real(cos_Kd)) / a
            
        K_real.append(np.real(K) * a / np.pi) # Normalize to pi/a
        in_gap.append(gap)
        
    return np.array(K_real), np.array(in_gap)

def calculate_transmission(n1, d1, n2, d2, N_cells, w_range_normalized, theta_inc_deg=0):
    """
    Calculates Transmission T for a finite stack of N unit cells.
    Assumed embedded in Air (n=1) or Medium n1?
    Let's assume structure is Air | (n1 d1, n2 d2)*N | Air
    Or (n1 d1, n2 d2)*N embedded in n1?
    Usually "Transmission" implies external incidence.
    Let's assume Air (n0=1) -> Stack -> Air (nS=1).
    """
    n0 = 1.0
    ns = 1.0
    a = d1 + d2
    
    T_list = []
    
    theta = np.deg2rad(theta_inc_deg)
    
    for F in w_range_normalized:
        w_c = F * (2 * np.pi) / a
        
        # Incident ky (in air)
        ky = n0 * w_c * np.sin(theta)
        
        kz0 = get_kz(n0, w_c, ky)
        kzs = get_kz(ns, w_c, ky)
        kz1 = get_kz(n1, w_c, ky)
        kz2 = get_kz(n2, w_c, ky)
        
        # Build Matrix Total
        
        # Air -> 1
        r01 = (kz0 - kz1) / (kz0 + kz1)
        t01 = 2 * kz0 / (kz0 + kz1)
        M_in = (1/t01) * np.array([[1, r01], [r01, 1]], dtype=complex)
        
        # Unit Cell (1->2->1)
        # Note: If we define unit cell as (d1, d2), it ends in 1? No, 1->2 (end of cell) -> 1 (start of next)
        # Yes, standard cell calculates effect of (d1+d2).
        
        # I12
        r12 = (kz1 - kz2) / (kz1 + kz2)
        t12 = 2 * kz1 / (kz1 + kz2)
        I12 = (1/t12) * np.array([[1, r12], [r12, 1]], dtype=complex)
        
        # I21
        r21 = (kz2 - kz1) / (kz2 + kz1)
        t21 = 2 * kz2 / (kz2 + kz1)
        I21 = (1/t21) * np.array([[1, r21], [r21, 1]], dtype=complex)
        
        P1 = get_propagation_matrix(kz1, d1)
        P2 = get_propagation_matrix(kz2, d2)
        
        M_cell = I21 @ P2 @ I12 @ P1
        
        # M_stack = (M_cell)^N
        # Efficient power?
        M_stack = np.linalg.matrix_power(M_cell, N_cells)
        
        # However, the finite stack usually ends at Layer 2? Or Layer 1?
        # (n1 d1, n2 d2) repeated N times.
        # Ends after d2 of Nth cell. 
        # But M_cell includes I21 (jump back to 1). 
        # So M_stack maps (Start of 1) -> (Start of N+1).
        # We need (Start of 1) -> (End of N in 2).
        # So we should remove the last I21? 
        # M_total = I_2_Air * P2 * I12 * P1 .... * I_Air_1
        
        # Let's construct manually carefully.
        # M_total = I_2_Air * (P2 * I12 * P1 * I21)^(N-1) * (P2 * I12 * P1) * I_Air_1
        # No, simpler:
        # Stack is N copies of (L1, L2).
        # M_period = P2 @ I12 @ P1 @ I21 ?
        # Let's stick to M_cell mapping 1_start -> 1_start.
        # M_stack_internal = M_cell^N 
        # This maps Field at 0 (inside 1) to Field at a*N (inside "virtual" 1 after stack).
        # But physically we exit from 2 to Air.
        
        # Correct approach for finite stack in Air:
        # M = I_2_S @ P2 @ I12 @ P1 @ (I21 @ P2 @ I12 @ P1)^(N-1) @ I01?
        # Too complicated.
        # Let's just define M_cell_physical = P2 @ I12 @ P1. (Maps start of 1 -> end of 2)
        # Then M_total = I_2s @ (M_cell_phys @ I_21)^(N-1) @ M_cell_phys @ I01.
        
        # Or Just loop N times.
        M_curr = np.eye(2, dtype=complex)
        
        # 1. Air -> 1
        M_curr = M_curr @ M_in
        
        # N times (1 -> 2)
        for _ in range(N_cells):
            M_curr = I12 @ P1 @ M_curr # Note order: M_new * current. Left mult?
            # Matrix relates E_0 = M E_final? Or E_final = M E_0?
            # Standard: [U0; V0] = M [Us; Vs]. (Input = M * Output)
            # Then M_tot = M1 * M2 ...
            # M_in (Air->1) maps Air fields to 1 fields.
            # M_P1 (Prop 1) maps 1(0) to 1(d1).
            # So [E_Air] = M_in [E_1_start] = M_in P1^-1 ... ? No
            
            # Convention: [E_in] = M [E_out].
            # [E_Air] = I_01 [E_1]
            # [E_1_0] = P_1^(-1) [E_1_d] ? No P matrix usually defined forward.
            # Yariv: [E(0)] = M [E(d)].
            # M = I_01 * M_layer1 * I_12 * ...
            pass
        
        # Let's use clean loop M_total.
        # Assumes [E_inc; E_ref] = M_total [E_trans; 0]
        
        # 1. Interface Air -> 1
        M_total = M_in
        
        # Loop cells
        for _ in range(N_cells):
            # Prop 1
            M_total = P1 @ M_total # P1? Or P1_backward?
            # Standard M (0->d): [E0] = [[e^iphi, 0],[0...]] [Ed]?
            # No, if [E+, E-] vector:
            # E+(d) = E+(0) e^{ikd} => E+(0) = E+(d) e^{-ikd}
            # So P_matrix for (0->d) in formulation U(0)=M U(d) should use e^{-ikd}?
            # My get_propagation_matrix uses e^{-ikd} at (0,0)?
            # Yes: e^{-1j * phi}. This matches backward propagation freq (0->d).
            # So M_total building up from left (Source side) is correct.
            
            # Interface 1 -> 2
            M_total = I12 @ M_total
            
            # Prop 2
            M_total = P2 @ M_total
            
            # Interface 2 -> 1 (if not last)
            # Actually, inside the loop we go 1->2. Next iteration starts at 1, so need 2->1.
            # But wait, the loop represents (1, 2).
            # If N > 1, after layer 2, we have interface 2->1.
            if _ < N_cells - 1:
                M_total = I21 @ M_total
                
        # Final Interface 2 -> Substrate (Air)
        r2s = (kz2 - kzs) / (kz2 + kzs)
        t2s = 2 * kz2 / (kz2 + kzs)
        I2s = (1/t2s) * np.array([[1, r2s], [r2s, 1]], dtype=complex)
        
        M_total = I2s @ M_total
        
        # Transmittance T = |1/M11|^2 * (ks/k0)?
        # T = (ns/n0) * |t|^2 ?
        # For [1, r] = M [t, 0], we have 1 = M11 * t. => t = 1/M11.
        # Transmittance T = (Real(kzs)/Real(kz0)) * |t|^2?
        # Yes for TE.
        
        t_coeff = 1.0 / M_total[0, 0]
        T = np.real(kzs) / np.real(kz0) * np.abs(t_coeff)**2
        T_list.append(T)
        
    return np.array(T_list)

if __name__ == "__main__":
    # Quick Test
    # Quarter wave stack: n1 d1 = n2 d2 = lambda0 / 4
    # Gap at lambda0. (omega0)
    # n1=1, n2=2. lambda0=1. a = d1+d2.
    # d1 = 1/4, d2 = 1/8.
    
    n1 = 1.5
    d1 = 0.5
    n2 = 2.5
    d2 = 0.3 # n1d1=0.75, n2d2=0.75 matched
    # Bragg: n1 d1 = n2 d2 = L/4. L=3.0?
    
    w_range = np.linspace(0.0, 1.0, 100)
    K, gap = calculate_dispersion(n1, d1, n2, d2, w_range)
    print("Gap indices:", np.where(gap)[0])
