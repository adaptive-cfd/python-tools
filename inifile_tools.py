"""
This script contains functions that deal with modfying the ini files
"""
import numpy as np
import bcolors

list_names = ['ux','uy','uz','p','vor','vort','vorticity','vorx','vory','vorz','vorabs','vor-abs','helx','hely','helz','helabs','hel-abs','div','divu','divergence','diss','dissipation','gradpx','gradpy','gradpz','uxdx', 'uxdy', 'uxdz','uydx','uydy','uydz','uzdx','uzdy','uzdz','uxdxx','uxdyy','uxdzz','uydxx','uydyy','uydzz','uzdxx','uzdyy','uzdzz','mask','usx','usy','usz','color','sponge']
list_save_names = ['scalar1', 'scalar2', 'scalar3', 'scalar4', 'scalar5', 'scalar6', 'scalar7', 'scalar8', 'scalar9']
list_statistics_names = ['ux-avg','ux-var','uy-avg','uy-var','uz-avg','uz-var','p-avg','p-var','umag-avg','umag-var','divu-avg','div-avg','divu-var','div-var','vort-avg','vor-avg','vort-var','vor-var','vorabs-avg','vorabs-var','helabs-avg','helabs-var','dissipation-avg','dissipation-var','uxdx-avg','uxdy-avg','uxdz-avg','uydx-avg','uydy-avg','uydz-avg','uzdx-avg','uzdy-avg','uzdz-avg','uxdx2-avg','uxdy2-avg','uxdz2-avg','uydx2-avg','uydy2-avg','uydz2-avg','uzdx2-avg','uzdy2-avg','uzdz2-avg','ux-2-avg','uy-2-avg','uz-2-avg','uxuy-avg','uxuz-avg','uyuz-avg','uxp-avg','uyp-avg','uzp-avg','uxuy-cov','uxuz-cov','uyuz-cov','uxp-cov','uyp-cov','uzp-cov']

# This routine is WABBIT specific, so it actually belongs in WABBIT_TOOLS
def check_parameters_for_stupid_errors( file ):    
    """
    For a given WABBIT parameter file, check for the most common stupid errors
    the user can commit: Jmax<Jmin, negative time steps, etc.
    Ths function should be used on supercomputers at every job submission; I added
    it to my launch wrappers.
    
    Input:
    ------
    
        file:  string
            The file to be checked
    
    Output:
    -------
        Warnings are printed on screen directly.
    
    """
    import os
    import insect_tools
    #     # loop over all lines
    #     for line in f:
    #         line = line.lstrip()
    #         line = line.rstrip()
    #         if len(line)>0:
    #             if ';' in line:
    #                 line = line[0:line.index(";")]
    #             if len(line)>0:
    #                 if '[' in line and ']' in line:
    #                     print(bcolors.OKBLUE + line + bcolors.ENDC)
    #                 else:
    #                     print(line)
    # print('~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~')

    print("We scan %s for stupid errors." % (file) )

    # check if the file exists, at least
    if not os.path.isfile(file):
        raise ValueError("Stupidest error of all: we did not find the INI file.")

    wavelet         = get_ini_parameter(file, 'Wavelet', 'wavelet', str, default="CDF40")       
    root_folder = os.path.dirname(file)+'/'
    if root_folder == '/':
        root_folder = './'
        
    # since 05 Jul 2023, g is set automatically, unless we do something stupid.
    if wavelet == 'CDF20':
        g_default, Bs_min, Bs_leaf_first = 1, 4, 0
    elif wavelet=='CDF22':
        g_default, Bs_min, Bs_leaf_first = 2, 6, 6
    elif wavelet=='CDF24':
        g_default, Bs_min, Bs_leaf_first = 4, 10, 12
    elif wavelet=='CDF26':
        g_default, Bs_min, Bs_leaf_first = 6, 14, 18
    elif wavelet=='CDF28':
        g_default, Bs_min, Bs_leaf_first = 8, 18, 24
    elif wavelet=='CDF40':
        g_default, Bs_min, Bs_leaf_first = 3, 8, 0
    elif wavelet=='CDF42':
        g_default, Bs_min, Bs_leaf_first = 4, 10, 12
    elif wavelet=='CDF44':
        g_default, Bs_min, Bs_leaf_first = 6, 14, 18
    elif wavelet=='CDF46':
        g_default, Bs_min, Bs_leaf_first = 8, 18, 24
    elif wavelet=='CDF60':
        g_default, Bs_min, Bs_leaf_first = 5, 12, 0
    elif wavelet=='CDF62':
        g_default, Bs_min, Bs_leaf_first = 6, 14, 18
    elif wavelet=='CDF64':
        g_default, Bs_min, Bs_leaf_first = 8, 18, 24
    elif wavelet=='CDF66':
        g_default, Bs_min, Bs_leaf_first = 10, 22, 30
    elif wavelet=='CDF80':
        g_default, Bs_min, Bs_leaf_first = 7, 16, 0
    else:
        Bs_min = 30
        g_default = 1
        
    jmax            = get_ini_parameter(file, 'Blocks', 'max_treelevel', int)
    jmin            = get_ini_parameter(file, 'Blocks', 'min_treelevel', int, default=1)
    jini            = get_ini_parameter(file, 'Blocks', 'ini_treelevel', int, default=jmin)
    adapt_tree      = get_ini_parameter(file, 'Blocks', 'adapt_tree', int, default=1)
    adapt_inicond   = get_ini_parameter(file, 'Blocks', 'adapt_inicond', int, default=adapt_tree)
    ceps            = get_ini_parameter(file, 'Blocks', 'eps')
    bs              = get_ini_parameter(file, 'Blocks', 'number_block_nodes', int, vector=True)
    g               = get_ini_parameter(file, 'Blocks', 'number_ghost_nodes', int, default=g_default)
    g_rhs           = get_ini_parameter(file, 'Blocks', 'number_ghost_nodes_rhs', int, default=g)
    dealias         = get_ini_parameter(file, 'Blocks', 'force_maxlevel_dealiasing', int)
    Neqn            = get_ini_parameter(file, 'Blocks', 'number_equations', int)
    Neqn_rhs        = get_ini_parameter(file, 'Blocks', 'number_equations_rhs', int, default=Neqn)
    refinement_indicator = get_ini_parameter(file, 'Blocks', 'refinement_indicator', str, default='everywhere')
    coarsening_indicator = get_ini_parameter(file, 'Blocks', 'coarsening_indicator', str, default='threshold-state-vector')
    dim             = get_ini_parameter(file, 'Domain', 'dim', int)
    L               = get_ini_parameter(file, 'Domain', 'domain_size', vector=True)
    L_crop_min      = get_ini_parameter(file, 'Domain', 'domain_cropping_min', vector=True, default=np.array([0.0]*dim), keyword_legacy="domain_slice_min")
    L_crop_max      = get_ini_parameter(file, 'Domain', 'domain_cropping_max', vector=True, default=np.array([1.0]*dim), keyword_legacy="domain_slice_max")
    discretization  = get_ini_parameter(file, 'Discretization', 'order_discretization', str)
    physics_type    = get_ini_parameter(file, 'Physics', 'physics_type', str)
    time_step_method = get_ini_parameter( file, 'Time', 'time_step_method', str, default="RungeKuttaGeneric")
    CFL              = get_ini_parameter( file, 'Time', 'CFL', float, default=1.0)
    CFL_eta          = get_ini_parameter( file, 'Time', 'CFL_eta', float, default=0.99)
    CFL_nu           = get_ini_parameter( file, 'Time', 'CFL_nu', float, default=0.99*2.79/(float(dim)*np.pi**2))
    if physics_type == 'ACM-new':
        c0           = get_ini_parameter( file, 'ACM-new', 'c_0', float)
        nu           = get_ini_parameter( file, 'ACM-new', 'nu', float)
        uinfty       = get_ini_parameter( file, 'ACM-new', 'u_mean_set', float, vector=True, default=[0.0,0.0,0.0])
        skew_symmetry= get_ini_parameter( file, 'ACM-new', 'skew_symmetry', int, default=0)
    elif physics_type == 'NSPP':
        c0           = get_ini_parameter( file, 'NSPP', 'c_0', float)
        nu           = get_ini_parameter( file, 'NSPP', 'nu', float)
        uinfty       = get_ini_parameter( file, 'NSPP', 'u_mean_set', float, vector=True, default=[0.0,0.0,0.0])
        skew_symmetry= get_ini_parameter( file, 'NSPP', 'skew_symmetry', int, default=0)
    ceta         = get_ini_parameter( file, 'VPM', 'C_eta', float, default=0.0)
    penalized    = get_ini_parameter( file, 'VPM', 'penalization', bool, default=False)
    
    geometry     = get_ini_parameter( file, 'VPM', 'geometry', str, default='default', verbose=False)
    if geometry == "default":
        # this INI file has thenew structure
        geometries = get_ini_parameter( file, 'VPM', 'geometries', str, default='default', verbose=False).lower().split()
        N_geometries = get_ini_parameter( file, 'VPM', 'n_geometries', int, default=1, verbose=False)
    else:
        # old structure, one keyword
        geometries = [geometry]
        N_geometries = 1
    del geometry
    
    mask_time_independent_part = get_ini_parameter( file, 'VPM', 'mask_time_independent_part', bool, default=True)
    
    
    
    sponged      = get_ini_parameter( file, 'Sponge', 'use_sponge', bool, default=False)
    csponge      = get_ini_parameter( file, 'Sponge', 'C_sponge', float, default=0.0)
    sponge_type  = get_ini_parameter( file, 'Sponge', 'sponge_type', str, default='default')
    L_sponge     = get_ini_parameter( file, 'Sponge', 'L_sponge', default=0.0)
    time_max     = get_ini_parameter( file, 'Time', 'time_max', float)
    dt_save      = get_ini_parameter( file, 'Time', 'write_time', float)
    write_method = get_ini_parameter( file, 'Time', 'write_method', str, default="fixed_time").lower()
    write_freq   = get_ini_parameter( file, 'Time', 'write_freq', int, default=0)
    time_stepper = get_ini_parameter( file, 'Time', 'time_step_method', str, default="RungeKuttaGeneric")
    CFL          = get_ini_parameter( file, 'Time', 'CFL', float, default=0.5)
    CFL_nu       = get_ini_parameter( file, 'Time', 'CFL_nu', float, default=0.99*2.79/(float(dim)*np.pi**2) )
    CFL_eta      = get_ini_parameter( file, 'Time', 'CFL_eta', float, default=0.99)
    filter_type  = get_ini_parameter( file, 'Discretization', 'filter_type', str, default='no_filter')
    filter_freq  = get_ini_parameter( file, 'Discretization', 'filter_freq', int, default=-1)
    useCoarseExtension = get_ini_parameter(file, 'Blocks', 'useCoarseExtension', int, default=0)
    useSecurityZone    = get_ini_parameter(file, 'Blocks', 'useSecurityZone', int, default=0)
    threshold_state_vector_component = get_ini_parameter(file, 'Blocks', 'threshold_state_vector_component', int, vector=True, default=[])

    # free flight
    physics_free_flight   = get_ini_parameter( file, 'FreeFlightSolver', 'use_free_flight_solver', bool, default=0)
    timestepper_free_flight = "FSI" in time_stepper

    # scalars
    use_passive_scalar = get_ini_parameter(file, 'Scalars', 'use_passive_scalar', int, default=0)
    N_scalars = get_ini_parameter(file, 'Scalars', 'N_scalars', int, default=0)

    # time statistics
    time_statistics = get_ini_parameter( file, 'Time-Statistics', 'time_statistics', int, default=0 )
    N_time_statistics = get_ini_parameter( file, 'Time-Statistics', 'N_time_statistics', int, default=0 )
    time_statistics_names = get_ini_parameter( file, 'Time-Statistics', 'time_statistics_names', str, vector=True, default=[])
    read_from_files_time_statistics = get_ini_parameter( file, 'Time-Statistics', 'read_from_files_time_statistics', bool, default=False )
    time_statistics_start_time = get_ini_parameter( file, 'Time-Statistics', 'time_statistics_start_time', float, default=0.0 )

    
    # user gave just a number for bs, which is used in all directions:
    if bs.shape[0] == 1:
        bs = np.asarray( 3*[bs[0]] )
    
    dx = L[0]*2**-jmax/(bs[0])
    keta = np.sqrt(ceta*nu)/dx

    dxdydz = L[:dim]*(2**-jmax)/bs[:dim]
    if dim == 2: dxdydz = np.append(dxdydz, 0.0)

    print("=======================================================================================")
    print("Bs= %i   g= %i  g_rhs= %i   dim= %i   Jmax= %i   L= %2.2f %s~~> dx= %2.3e   N_equi= %i   N= %i per unit length%s" % 
          (bs[0],g,g_rhs, dim,jmax,L[0],bcolors.OKBLUE, dx, int(L[0]/dx), int(1.0/dx), bcolors.ENDC))
    
    if ('CDF4' in wavelet and "4th" in discretization) or ('CDF2'in wavelet and '2nd' in discretization) or ('CDF6' in wavelet and '6th' in discretization) or ('CDF8' in wavelet and '8th' in discretization):
        print("discretization=%s %s~~>matches wavelet %s%s" % (discretization, bcolors.OKBLUE, wavelet, bcolors.ENDC))
    else:
        print("discretization=%s %s~~>check if that matches wavelet wavelet %s%s" % (discretization, bcolors.FAIL, wavelet, bcolors.ENDC))
    
    if sponged:
        print("use_sponge=%i   type=%s   C_sponge=%2.2e   L_sponge=%2.2f %s==> Ntau  = %2.2f%s" % 
              (sponged, sponge_type, csponge, L_sponge, bcolors.OKBLUE, L_sponge/(c0*csponge), bcolors.ENDC))
    
    if abs(dxdydz[0]-dxdydz[1])>1.0e-10 or abs(dxdydz[0]-dxdydz[2])>1.0e-10 or abs(dxdydz[2]-dxdydz[1])>1.0e-10:
        print('\nResolution is not isotropic. dx=(/ %e , %e , %e /)' % (dxdydz[0],dxdydz[1],dxdydz[2]))
        print('N_equi = (/ %i , %i , %i /)' % (int(L[0]/dxdydz[0]), int(L[1]/dxdydz[1]), int(L[2]/dxdydz[2]) if dim==3 else 0))
        print('K_eta = (/ %f , %f , %f /)\n' % (np.sqrt(ceta*nu)/dxdydz[0], np.sqrt(ceta*nu)/dxdydz[1], np.sqrt(ceta*nu)/dxdydz[2] if dim==3 else 0))
    
    print("dt_CFL= %2.3e" % (CFL*dx/c0))
    print("filter_type= %s filter_freq=%i" % (filter_type, filter_freq))
    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    print('\n-- time')
    print("   Tmax = %2.2f" % (time_max), end="") 
    print("   CFL = %2.2f" % (CFL), end="") 
    print("   CFL_eta = %2.2f" % (CFL_eta), end="") 
    print("   CFL_nu = %2.3f" % (CFL_nu))
    col = bcolors.WARNING if write_method != 'fixed_time' else bcolors.OKBLUE
    txt = " !!! unusual !!!" if write_method != 'fixed_time' else ""
    print("   write_method = %s%s%s%s" % (col, write_method, txt, bcolors.ENDC), end="")
    if write_method == 'fixed_time':
        print("   dt_save = %2.3f %sT%s" % (dt_save,bcolors.OKBLUE, bcolors.ENDC), end="")
        if dt_save > 0:
            print("   N_save = %s%i%s" % (bcolors.OKBLUE, int(round(time_max/dt_save)), bcolors.ENDC), end="")
    else:
        # fixed_freq / fixed_frequ: output is written every write_freq iterations
        print("   dt_save = %i it" % (write_freq), end="")
    print("\n   time_stepper = %s" % (time_stepper))

    
    
    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    print('\n-- grid')
    print("   Bs = (%i %i %i)  L=(%2.1f, %2.1f, %2.1f) V=%2.1f   Jmin = %i   Jmax = %i   N = %i per unit length" % 
          ( bs[0], bs[1], bs[2], L[0], L[1], L[2] if dim==3 else 0, np.prod(L[:dim]), jmin, jmax, int(1.0/dx)))
    if np.any(L_crop_min > 0) or np.any(L_crop_max < 1):
        print("   domain is cropped to: (%2.2f, %2.2f, %2.2f) - (%2.2f, %2.2f, %2.2f) with active volume = %2.2f" % 
              (L_crop_min[0]*L[0], L_crop_min[1]*L[1], L_crop_min[2]*L[2] if dim==3 else 0, L_crop_max[0]*L[0], L_crop_max[1]*L[1], L_crop_max[2]*L[2] if dim==3 else 0, np.prod(L[:dim] * (L_crop_max[:dim] - L_crop_min[:dim]))))
    print("   Nequi = %i**%i up to %i**%i" % (int(bs[0]*2**jmin), dim, int(bs[0]*2**jmax), dim) )
    print("   Péclet = c0*dx_min/nu = %f" %(c0*dx/nu))
    
    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    uinfty_mag = np.linalg.norm(np.asarray(uinfty))
    print('\n-- ACM')
    print("   nu = %2.2e   Re0=1/nu = %2.2e   C_0 = %2.2e   u_infty = %2.2e   Mach = %2.2e" % (nu, 1.0/nu if nu != 0 else 1e200, c0, uinfty_mag, uinfty_mag/c0))
    col = bcolors.WARNING if skew_symmetry == 0 else bcolors.OKBLUE
    txt = " !!! unusual !!!" if skew_symmetry == 0 else ""
    print("   skew_symmetry = %s%i%s%s" % (col, skew_symmetry,txt,bcolors.ENDC))
    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    print('\n-- wavelet')
    print("   C_eps = %2.2e" % (ceps), end="")
    print("   wavelet = %s" % ( wavelet), end="")
    col = bcolors.WARNING if dealias == 1 else bcolors.OKBLUE
    txt = " !!! unusual !!!" if dealias == 1 else ""
    print("   dealias = %s%i%s%s" % ( col, dealias, txt, bcolors.ENDC ), end="")
    col = bcolors.WARNING if adapt_tree == 0 else bcolors.OKBLUE
    txt = " !!! unusual !!!" if adapt_tree == 0 else ""
    print("   adapt_tree = %s%i%s%s" % ( col, adapt_tree, txt, bcolors.ENDC ))
    
    col = bcolors.WARNING if refinement_indicator == 'everywhere' else bcolors.OKBLUE
    txt = " !!! unusual !!!"  if refinement_indicator == 'everywhere' else ""
    print("   useCoarseExtension = %i useSecurityZone = %i  refinement_indicator = %s%s%s%s" % (useCoarseExtension, useSecurityZone, 
                                                                                              col, refinement_indicator, txt, bcolors.ENDC))
    
    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    print('\n-- penalization')
    if penalized == 1:
        print("   use_penalization= %i  N_geometries=%i  C_eta= %2.2e %s    ~~> K_eta = %2.2f%s" % 
              (penalized, N_geometries, ceta, bcolors.OKBLUE, keta, bcolors.ENDC))
        for i, geom in enumerate(geometries):
            print("   geometry[%i]=%s" % (i+1, geom))
        print("   soft_penalization_startup= %i tau=%f" % (  get_ini_parameter( file, 'VPM', 'soft_penalization_startup', bool, default=False),
                                                             get_ini_parameter( file, 'VPM', 'penalization_startup_tau', float, default=0.20) ))
        
        dt_C0 = CFL * dx / c0
        print("   FYI: free C_eta given CFL condition is %e" % (dt_C0/CFL_eta))
        
    else:
        print("   use_penalization= %i %s~~~> no penalization used! %s" % 
              (penalized, bcolors.OKBLUE, bcolors.ENDC))
    
    if N_geometries > 1:
        bcolors.err("WARNING ! This INI file contains several geometries, for which the check routine is not yet ready!!!")
    
    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    #                                     INSECTS
    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # loop over all geometries and check if it an insect
    insect_id = 1
    for i_geom, geom in enumerate(geometries):
        if geom.lower() != "insect": continue

        # we have an insect, check in what section it is
        insect_section = f"Insect{insect_id}"
        if insect_id == 1:
            insect_section = "Insects"
            if not section_exists(file, insect_section): insect_section = f"Insect{insect_id}"
        else: insect_section = f"Insect{insect_id}"
        if not section_exists(file, insect_section):
            bcolors.err(f"Insect {insect_id} is set but we did not find section [{insect_section}] in the ini file! Check if you have a section for this insect and if it is correctly named.")
            continue

        h_wing = get_ini_parameter( file, insect_section, 'WingThickness', float, default=0.0)
        print(f'\n-- insect {insect_id}')
        if h_wing/dx > 4.5:
            color = bcolors.OKGREEN
        elif h_wing/dx <= 4.5 and h_wing/dx >= 3.49:
            color = bcolors.WARNING
        else:
            color = bcolors.FAIL
            
        print('   h_wing/dx = %s%2.2f%s' % (color, h_wing/dx, bcolors.ENDC))
        print('')
        
        coff = bcolors.ENDC        
        cl,cr,cr2,cl2,cb = '\033[30m','\033[30m','\033[30m','\033[30m','\033[30m'
        
        if get_ini_parameter(file, insect_section, 'RightWing', bool, default=False):
            cr = bcolors.OKBLUE# '\033[37m'
        if get_ini_parameter(file, insect_section, 'LeftWing', bool, default=False):
            cl = bcolors.OKBLUE#'\033[37m'
        if get_ini_parameter(file, insect_section, 'RightWing2', bool, default=False):
            cr2 = bcolors.OKBLUE#'\033[37m'
        if get_ini_parameter(file, insect_section, 'LeftWing2', bool, default=False):
            cl2 = bcolors.OKBLUE#'\033[37m'    
        if get_ini_parameter(file, insect_section, 'BodyType', str, default='nobody') != "nobody":
            cb = bcolors.OKBLUE#'\033[37m'    
        
        print("%s.==-.%s   configuration   %s.-==.%s  " % (cl,coff,cr,coff))
        print("%s \\()8`-._%s  %s`.   .'%s  %s_.-'8()/ %s  " % (cl,coff, cb, coff, cr, coff))
        print("%s (88'   ::.%s  %s\\./%s  %s.::   '88)%s   " % (cl,coff, cb, coff, cr, coff))
        print("%s  \\_.'`-::::.%s%s(#)%s%s.::::-'`._/    %s" % (cl,coff, cb, coff, cr, coff))
        print("    %s`._... .q%s%s(_)%s%sp. ..._.' %s" % (cl,coff, cb, coff, cr, coff)       )
        print("    %s  ''-..-'%s%s|=|%s%s`-..-''%s" % (cl,coff, cb, coff, cr, coff))
        print("    %s  .''' .'%s%s|=|%s%s`. `''.%s   " % (cl2,coff, cb, coff, cr2, coff))
        print("    %s,':8(o)./%s%s|=|%s%s\\.(o)8:`.%s" % (cl2,coff, cb, coff, cr2, coff))
        print("  %s (O :8 ::/ %s%s\\_/%s%s \\:: 8: O) %s" % (cl2,coff, cb, coff, cr2, coff))      
        print("  %s  \\O `::/ %s    %s  \\::' O/%s" % (cl2,coff, cr2, coff))
        print("  %s   ''--'  %s     %s  `--''%s" % (cl2,coff, cr2, coff))

        
        # when using insects, we may read various extra files. check if they are present.
        body_motion   = get_ini_parameter( file, insect_section, 'BodyMotion', str, default='none')
        wing_motion_L = get_ini_parameter( file, insect_section, 'FlappingMotion_left', str, default='none')
        wing_motion_R = get_ini_parameter( file, insect_section, 'FlappingMotion_left', str, default='none')
        WingShape = get_ini_parameter( file, insect_section, 'WingShape', str, default='none')
        print("")
        print("")
        print("   BodyMotion           = %s" % (body_motion))
        print("   FlappingMotion_left  = %s" % (wing_motion_L))
        print("   FlappingMotion_right = %s" % (wing_motion_R))
        print("   WingShape            = %s" % (WingShape))
        print("")
        
        if body_motion == 'kinematics_loader' or wing_motion_L=='kinematics_loader' or wing_motion_R=='kinematics_loader':
            print( "   kineloader is used !")
            kineloader_file = get_ini_parameter( file, insect_section, 'infile_kineloader', str, default='')
            
            if kineloader_file == '':
                bcolors.err('Kineloader used but no infile given!  body_motion=%s wing_motion=(%s  %s)' % (body_motion, wing_motion_L, wing_motion_R) )
            
            if not os.path.isfile(root_folder+kineloader_file):
                bcolors.err('Kineloader used file not found ! body_motion=%s wing_motion=(%s  %s)\n infile=%s' % (body_motion, wing_motion_L, wing_motion_R, kineloader_file) )

        if wing_motion_L=='from_file' or wing_motion_R=='from_file':
            kineloader_file = get_ini_parameter( file, insect_section, 'infile', str, default='')
            print( f"   wing kinematics from file is used ! infile={kineloader_file}")
            if kineloader_file == '':
                bcolors.err('Kineloader used but no infile given!  body_motion=%s wing_motion=(%s  %s)' % (body_motion, wing_motion_L, wing_motion_R) )
            
            if not os.path.isfile(root_folder+kineloader_file):
                bcolors.err('Kineloader used file not found ! wing_motion=(%s  %s)\n infile=%s' % (wing_motion_L, wing_motion_R, kineloader_file) )

        if body_motion == 'free_flight':
            print( "   free flight is used ! use_free_flight_solver=%i, timestepper=%s" % (physics_free_flight, time_step_method))
            if not physics_free_flight:
                bcolors.err('Free flight is used but use_free_flight_solver=0 in [FreeFlightSolver] section!  body_motion=%s wing_motion=(%s  %s)' % (body_motion, wing_motion_L, wing_motion_R) )
            if not timestepper_free_flight:
                bcolors.err('Free flight is used but time_step_method does not contain FSI!  body_motion=%s wing_motion=(%s  %s)' % (body_motion, wing_motion_L, wing_motion_R) )

        if get_ini_parameter( file, insect_section, 'BodyType', str, default="ellipsoid") == "superSTL":
            bodySTL = root_folder + get_ini_parameter( file, insect_section, 'BodySuperSTLfile', dtype=str, default="not-given")
            if not os.path.isfile(bodySTL):
                bcolors.err('BodySuperSTLfile file %s not found !' % (bodySTL) )
            else:
                print('BodySuperSTLfile file found !')

        if "from_file::" in WingShape:
            WingShape = root_folder + WingShape.replace("from_file::","")
            
        # check if wing shape files are present in simulation folder
        for wing_side, code in zip(['RightWing', 'LeftWing', 'RightWing2', 'LeftWing2'], ['R','L','2R','2L']):        
            if get_ini_parameter(file, insect_section, wing_side, bool, default=False):
                WingShape = get_ini_parameter( file, insect_section, 'WingShape'+code, str, default='UNKNOWN')
                label = "WingShape"+code
                print("  %s = %s" % (label.ljust(25), WingShape), end='')
                
                hw = h_wing
                if "from_file::" in WingShape:
                    WingShape = root_folder + WingShape.replace("from_file::","")                
                    if not os.path.isfile(WingShape):                        
                        bcolors.err('WingShape file %s not found !' % (WingShape) )
                        
                    hw = get_ini_parameter( WingShape, insect_section, "wing_thickness_value", default=h_wing)
                    
                # display wing thickness in grid points and color for unusual values (not an absolute criterion, though)
                if h_wing/dx > 4.5:
                    color = bcolors.OKGREEN
                elif h_wing/dx <= 4.5 and h_wing/dx >= 3.49:
                    color = bcolors.WARNING
                else:
                    color = bcolors.FAIL
                    
                print(' --->  h_wing/dx = %s%2.2f%s' % (color, hw/dx, bcolors.ENDC))
                    
        
   
        #----------------------------------------------------------------------
        # wing motion
        #----------------------------------------------------------------------
        for wing, wing_side in zip(['right', 'left', 'right2', 'left2'], ['RightWing','LeftWing','RightWing2','LeftWing2']):  
            # is the wing used?
            if get_ini_parameter(file, insect_section, wing_side, bool, default=False): 
                # yes its used
                wing_motion = get_ini_parameter( file, insect_section, 'FlappingMotion_'+wing, str, default='none')
                
                label = 'FlappingMotion_'+wing
                print("  %s = %s " % (label.ljust(25), wing_motion))
                
                if wing_motion == 'kinematics_loader':
                    kineloader_file = get_ini_parameter( file, insect_section, 'infile_kineloader', str, default='')
                                        
                    if kineloader_file == '':
                        bcolors.err('Kineloader used but no file given (Insects::infile_kineloader) !')
                    
                    if not os.path.isfile(root_folder+kineloader_file):
                        bcolors.err('Kineloader used, but file not found ! infile=%s' % (kineloader_file) )
                        
                        
                elif "from_file::" in wing_motion:
                    fname = root_folder + wing_motion.replace("from_file::","")
                    
                    if not os.path.isfile(fname):
                        bcolors.err('WingKinematics file %s not found !' % (fname) )
                        
        # collision testing
        insect_tools.collision_test_wrapper(file)
                    
        if exists_ini_parameter(file, insect_section, 'L_chord'):
            bcolors.warn("Deprecated (unused) parameter found: Insects::L_chord")
        if exists_ini_parameter(file, insect_section, 'L_span'):
            bcolors.warn("Deprecated (unused) parameter found: Insects::L_span")
        if exists_ini_parameter(file, insect_section, 'infile'):
            bcolors.err("Deprecated parameter found: Insects::infile WILL CAUSE ABORT; REMOVE! (or call insect-migration-assistant.py)")
             
                
        if time_step_method == 'RungeKuttaChebychev' and refinement_indicator == 'significant':
            bcolors.warn(""" 11/2025: We have encountered problems when combining refinement_indicator=significant and time_step_method=RungeKuttaChebychev.
            Combining those is no longer recommended - we now recommend you use RungeKuttaGeneric or even consider using refine_everywhere strategy.""")    
    
        x0_insect = get_ini_parameter( file, insect_section, 'x0', float, vector=True, default=L/2.0)
        if any(x0_insect>L_crop_max*L) or any(x0_insect<L_crop_min*L):
            print(x0_insect)
            print(L)
            bcolors.err('Insect placed outside of domain?' )
        
        if body_motion == "tethered" and mask_time_independent_part== False:
            bcolors.err("Body motion is tethered and mask_time_independent_part=0 -> unneccesary performance penalty. Set mask_time_independent_part=1.")
        
        # now, at last, we need to increment insect_id for the next insect, if any
        insect_id += 1
    
    # if penalized and np.any(geometries=='primitives-collection'):
    #     # MAYBE we use a fractal tree, let's check for now
    #     file_tree = get_ini_parameter(file, insect_section, 'fractal_tree_file', dtype=str)
    #     if not os.path.isfile(file_tree):
    #         bcolors.err('Fractal tree module in use but input file not found: '+file_tree)
        
    #     d_tree = np.loadtxt(get_ini_parameter(file, insect_section, 'fractal_tree_file', dtype=str), comments="%")
    #     d_tree *= get_ini_parameter(file, insect_section, 'fractal_tree_scaling')
        
    #     # file contains radius not diameter
    #     D_min = 2.0*np.min(d_tree[:,6])
    #     D_max = 2.0*np.max(d_tree[:,6])
    #     # tree height
    #     H_tree = np.max(d_tree[:,5])-np.min(d_tree[:,2])
        
    #     print('\n-- fractal tree:')
    #     print('   Dmin=%f (%2.2f dx) Dmax=%f (%2.2f dx)' %(D_min, D_min/dx, D_max, D_max/dx))
    #     print('   H_tree=%f H_tree/dx=%2.1f' % (H_tree, H_tree/dx)  )
    #     print('')
    
    print("======================================================================================")
    
    if (adapt_tree and (useCoarseExtension != 1 or useSecurityZone != 1)):
        bcolors.err('For stability it is recommended to set useCoarseExtension=1 and useSecurityZone=1')
    
    Neqn_expected = dim + 1 + (use_passive_scalar*N_scalars) + (time_statistics*N_time_statistics)
    Neqn_expected_rhs = dim + 1 + (use_passive_scalar*N_scalars)
    if physics_type == 'ACM-new' and Neqn != Neqn_expected:
        bcolors.err(
            f"For {dim}D ACM, you MUST set number_equations={Neqn_expected} (ux,uy{',uz' if dim == 3 else ''},p"
            f"{',' + str(N_scalars) + ' scalars' if use_passive_scalar else ''}"
            f"{',' + str(N_time_statistics) + ' time_statistics' if time_statistics else ''})"
        )
    if physics_type == 'ACM-new' and Neqn_rhs != Neqn_expected_rhs:
        bcolors.err(
            f"For {dim}D ACM, you MUST set number_equations_rhs={Neqn_expected_rhs} (ux,uy{',uz' if dim == 3 else ''},p"
            f"{',' + str(N_scalars) + ' scalars' if use_passive_scalar else ''})"
        )
    if adapt_tree and coarsening_indicator == 'threshold-state-vector':
        if len(threshold_state_vector_component) != Neqn:
            bcolors.err("You use the 'threshold-state-vector' coarsening indicator, so you MUST provide a threshold for EACH of the %i equations. You provided %i values." % (Neqn, len(threshold_state_vector_component)) )
        if np.any(np.array(threshold_state_vector_component) != 1):
            bcolors.warn("You use the 'threshold-state-vector' coarsening indicator. Any component of threshold_state_vector_component not being 1 is experimental. You should know what you are doing")
   
    if len(bs) > 1:
        bs = bs[0]

    if bs % 2 != 0:
        bcolors.err('The block size is bs=%i which is an ODD number.' % (bs) )

    if bs < 3:
        bcolors.err('The block size is bs=%i is very small or even negative.' % (bs) )
        
    if bs < Bs_min:
        bcolors.err("Block size Bs=%i too small for wavelet %s Bs_min=%i" % (bs, wavelet, Bs_min))
    
    if bs < Bs_leaf_first and adapt_tree==1:
        bcolors.warn("Block size Bs=%i too small for wavelet %s to use leaf_first adaption algorithm (Bs=%i). Performance will be slightly reduced" % (bs, wavelet, Bs_leaf_first))
          
    if g < g_default:
        bcolors.err("Not enough ghost nodes for wavelet %s g=%i < %i" % (wavelet, g, g_default) )      

    ## domain crop checks
    # check if domain crop is valid
    if any(L_crop_min < 0) or any(L_crop_max < L_crop_min) or any(L_crop_max > 1):
        bcolors.err('Domain crop is invalid: domain_crop_min and domain_crop_max have to be in [0,1]')
    def dyadic_level(x, jmax, tol=1e-10):
        """Smallest level j<=jmax so that x is an exact multiple of 1/2**j, or None if none exists."""
        for j in range(jmax + 1):
            val = x * 2**j
            if abs(val - round(val)) < tol:
                return j
        return None

    levels_min = [dyadic_level(x, jmax) for x in L_crop_min]
    levels_max = [dyadic_level(x, jmax) for x in L_crop_max]

    # check if domain crop is dyadic, i.e. representable exactly as k/2**j (j<=max_treelevel) on the octree grid
    if any(l is None for l in levels_min) or any(l is None for l in levels_max):
        bcolors.err('Domain crop is invalid: domain_crop_min and domain_crop_max have to be dyadic fractions (representable as k/2**j with j<=max_treelevel)')
    # check if dyadic representation is compatible with min_treelevel
    level_needed = max(levels_min + levels_max)
    if level_needed > jmin:
        bcolors.warn('Level needed for correct crop is: %i, but min_treelevel is %i. This will be automatically adjusted during the simulation.' % (level_needed, jmin))
        
    if penalized and adapt_inicond != 1 and jini < jmax:
        bcolors.err("""It is strongly discouraged to use adapt_inicond=0 when using penalization,
          because the initial mask at t=0 is not on the finest level Jmax (highest resolution).
          An alternative is to start from the finest, equidistant grid by setting ini_treelevel==max_treelevel,
          but that possibility is expensive (full memory required on startup).\n""")
            
    if refinement_indicator == "everywhere":
        bcolors.warn("Your refinement indicator is EVERYWHERE, which is unusual - are you sure you'd not rather use SIGNIFICANT ?")   
   
    if time_step_method == "RungeKuttaChebychev":
        if CFL_eta < 999:
            bcolors.warn('are you sure you did not forget to adjustl CFL_eta for the RKC scheme???')
        if CFL_nu < 999:
            bcolors.warn('are you sure you did not forget to adjustl CFL_nu for the RKC scheme???')
        if CFL != 0.75:
            bcolors.warn('are you sure you did not forget to adjustl CFL for the RKC scheme??? often we used 0.75.')    
            
    if time_step_method == "RungeKuttaGeneric":
        if CFL_eta > 1.0:
            bcolors.warn('are you sure you did not forget to adjustl CFL_eta for the RK scheme? it may be unstable.')
        if CFL_nu > 0.99*2.79/(float(dim)*np.pi**2):
            bcolors.warn('are you sure you did not forget to adjustl CFL_nu for the RK scheme? it may be unstable.')
        if CFL >  1.0:
            bcolors.warn('are you sure you did not forget to adjustl CFL for the RK scheme? it may be unstable.')    
            
    # if somebody modifies the standard parameter file, users have to update their
    # ini files they use. this is often forgoten and obnoxious. Hence, if we find
    # value sthat no longer exist, warn the user.
    if exists_ini_parameter( file, "Blocks", "number_data_fields" ) :
        bcolors.warn('Found deprecated parameter: [Blocks]::number_data_fields')

    if exists_ini_parameter( file, "Physics", "initial_cond" ) :
        bcolors.warn('Found deprecated parameter: [Physics]::initial_cond')

    if exists_ini_parameter( file, "Dimensionality", "dim" ) :
        bcolors.warn('Found deprecated parameter: [Dimensionality]::dim')

    if exists_ini_parameter( file, "DomainSize", "Lx" ) :
        bcolors.warn('Found deprecated parameter: [DomainSize]::Lx')

    if exists_ini_parameter( file, "Time", "time_step_calc" ) :
        bcolors.warn('Found deprecated parameter: [Time]::time_step_calc')
        
    if exists_ini_parameter( file, "ACM", "forcing" ):
        bcolors.warn('Found deprecated parameter: [ACM]::forcing')
        
    if exists_ini_parameter( file, "ACM", "forcing_type" ):
        bcolors.warn('Found deprecated parameter: [ACM]::forcing_type')
        
    if exists_ini_parameter( file, "ACM", "p_mean_zero" ):
        bcolors.warn('Found deprecated parameter: [ACM]::p_mean_zero')
        
    if exists_ini_parameter( file, "ACM", "compute_laplacian" ):
        bcolors.warn('Found deprecated parameter: [ACM]::compute_laplacian')
        
    if exists_ini_parameter( file, "ACM", "compute_nonlinearity" ):
        bcolors.warn('Found deprecated parameter: [ACM]::compute_nonlinearity')
    
    if exists_ini_parameter( file, "Blocks", "adapt_mesh" ):
        bcolors.warn('Found deprecated parameter: [Blocks]::adapt_mesh ===> adapt_tree')   
    
    HIT = get_ini_parameter( file, 'ACM-new', 'use_HIT_linear_forcing', bool, default=False)
    if HIT:
        print(type(HIT))
        print(HIT)
        bcolors.warn('You use HIT linear forcing, which is HIGHLY EXPERIMENTAL')

    jmax = get_ini_parameter( file, 'Blocks', 'max_treelevel', int)

    if jmax > 18:
        bcolors.warn('WABBIT can compute at most 18 refinement levels, you set more!')

    if sponged:
        # default value is TRUE so if not found, all is well
        mask_time_dependent = get_ini_parameter( file, 'VPM', 'mask_time_dependent_part', int, default=1)

        if mask_time_dependent != 1:
            bcolors.warn("""you use sponge, but mask_time_dependent_part=0! The sponge
            is treated as if it were time dependent because it does not have
            to be at the maximum refinement level.""")
  

    if skew_symmetry==1 and dealias==1:
        bcolors.warn("""You use ACM skew symmetry but still have force_maxlevel_dealiasing=1.
        As the whole point of skew symmetry is to get rid of dealiasing, this combination
        is unusual: check if that is really what you want. Code will run, though.\n""")  
    if skew_symmetry==0 and dealias == 0:
        bcolors.err('You use no dealiasing and no skew symmetry - that may be unstable!')
        
    if penalized and ceta <= 1.0e-15:
        bcolors.err('Penalization is used but C_eta=%e' % (ceta) )
        


    # -----------------saving section ---------------------------------
    N_fields_saved = get_ini_parameter( file, 'Saving', 'N_fields_saved', int)
    field_names = get_ini_parameter( file, 'Saving', 'field_names', str, vector=True)
    
    if len(field_names) != N_fields_saved:
        bcolors.err("You set N_fields_saved=%i but did not give the right number of names (%i given)!" %(N_fields_saved, len(field_names)))
        print(field_names)
    
    for field_name in field_names:
        if not field_name in list_names and not field_name in list_save_names and not field_name in list_statistics_names:
            bcolors.err('In field_names for saving, you have set %s_ %s _%s but that it might not be a valid choice! (List might not be up to date)' % (bcolors.FAIL,field_name, bcolors.ENDC))
    if physics_type == 'ACM-new':
        state_vector_names = ['ux', 'uy', 'uz', 'p'] if dim == 3 else ['ux', 'uy', 'p']
        if any(name not in [str(f).lower() for f in field_names] for name in state_vector_names):
            bcolors.warn("Saving::field_names does not contain the entire state vector (%s) - you will NOT be able to restart from the saved files (read_from_files)!" % (", ".join(state_vector_names)))
    
    # ----------------- time statistics section -----------------------------
    if time_statistics:
        if N_time_statistics != len( time_statistics_names ):
            bcolors.err("You set N_time_statistics=%i but did not give the right number of names (%i given)!" %(N_time_statistics, len( time_statistics_names )))

        for name in time_statistics_names:
            if not name in list_statistics_names:
                bcolors.err('In time_statistics_names, you have set %s_ %s _%s but that it might not be a valid choice! (List might not be up to date)' % (bcolors.FAIL,name, bcolors.ENDC))

        if time_statistics_start_time == 0.0:
            bcolors.warn('You set time_statistics_start_time=0.0, are you sure you do not want to pass an initial transient?')
        
        if Neqn_rhs != Neqn - N_time_statistics:
            bcolors.warn(f'You have time statistics enabled, you can set number_equations_rhs={Neqn - N_time_statistics} for memory and performance optimizations.')
      
    
    #-------------------------------
    # loop over ini file and check that each non-commented line with a "=" contains the trailing semicolon ";"
    with open(file) as f:
        # loop over all lines
        linenumber = 0
        for line in f:
            # remove trailing & leading spaces
            line = line.strip()
            linenumber += 1
            if line != "" :
                if line[0] != "!" and line[0] != "#" and line[0] != ";" :
                    if "=" in line and ";" not in line:
                        bcolors.warn('It appears the line #%i does not contain the semicolon' % (linenumber) )

    restart = get_ini_parameter( file, 'Physics', 'read_from_files', int)
    print("read_from_files=%i" %(restart))

    if restart == 1:
        bcolors.info("This simulation is being resumed from file")

        infiles = get_ini_parameter( file, 'Physics', 'input_files', str)
        infiles = infiles.split()

        if time_statistics and read_from_files_time_statistics:
            if len(infiles) != dim + 1 + N_time_statistics:
                bcolors.err(f"You set read_from_files_time_statistics=1 but did not give the right number of input files ({dim+1}+N_time_statistics={N_time_statistics} needed)!")
        else:
            if len(infiles) != dim + 1:
                bcolors.err(f"You set read_from_files=1 but did not give the right number of input files ({dim+1} needed)!")

        for file in infiles:
            file = file.strip().replace('"','').replace("'",'')
            print(f"Checking for infile = {file} ", end='')
            if os.path.isfile(file):
                print("%s%s%s" % (bcolors.OKGREEN, 'found.', bcolors.ENDC))
            else:
                print("%s%s%s" % (bcolors.BLINK + bcolors.FAIL, 'NOT FOUND !!', bcolors.ENDC))
                
    else:
        bcolors.info("This simulation is being started from initial condition (and not from file)")
#
def section_exists( inifile, section ):
    """
    Check if a section exists in the ini file.
    This uses a configparser, which is the standard python module to read ini files. It works with [Section] headers, but the keyword things probably need tweaking?
    """
    import configparser
    import os

    # check if the file exists, at least
    if not os.path.isfile(inifile):
        raise ValueError("Stupidest error of all: we did not find the INI file.")

    # initialize parser object
    config = configparser.ConfigParser(allow_no_value=True)
    # read (parse) inifile.
    config.read(inifile)

    return config.has_section(section)


#
def get_ini_parameter( inifile, section, keyword, dtype=float, vector=False, default=None, matrix=False, verbose=False, keyword_legacy=[] ):
    """
    From a given ini file, read [Section]::keyword and return the value
    If the value is not found, an error is raised, if no default is given.
    
    Input:
    ------
    
        inifile:  string
            File to read from
        section: string
            Section to find in file that contains the value eg "Hallo" to find in [Hallo]
        keyword: string
            Variable name to find (e.g. [Hallo]  param=1;)
        dtype: type
            return value data type
        vector: bool
            If true, we allow returning vectors (eg param=1 2 2 3; in the file), without the option, the conversion to
            dtype likely fails. Vectors can also be in the syntax:
                vct=1 2 2;   \n 
                vct=1,2 2;        \n             
                vct=(/1 2 2/)   \n                 
                vct=(/1,2,2/)   \n 
            because the fortran code can read both with and without commas.
        matrix: bool
            If true, return a matrix. A matrix is a vector that spans more than one line. It cannot be read using
            the default python CONFIGPARSER module, so we do it manually here.
            The matrix format is:
                matrix=(/ 2 ,3 4,4\n
                8,3,3,5\n
                8,2,2,2/)\n
            Again, the use of commas is optional. The fortran code seems to be more restrictive: I think it
            can only read values separated by a SINGLE SPACE. If one row has a different length, reading will fail.
        verbose: bool
            If true, print some information about what is being read.
        keyword_legacy: list of strings
            If the keyword is not found, we will also check if any of the legacy keywords are present. This is useful if we renamed a keyword in the ini file, but want to keep backward compatibility.
        default: value
            If the entry in ini file is not found, this value is returned instead. If no default is given, not finding raises ValueError
        
    
    Output:
    -------
        the value, maybe an np.ndarray
    
    """
    import configparser
    import os
    import numpy as np
    # regular expressions:
    import re

    # check if the file exists, at least
    if not os.path.isfile(inifile):
        raise ValueError(f"Stupidest error of all: we did not find the INI file: {inifile}")

    if not isinstance(vector, bool):
        raise ValueError("get_ini_parameter is called incorrectly (maybe you forgot to set defaul= in the call?")

    # a matrix is something that starts with (/ (FORTRAN style) and it extends
    # over many lines. this is incompatible with the python ini files parser
    if matrix:
        fid = open( inifile, 'r')      
        found_section, found = False, False
        rows = []
        
        for line in fid:
            # remove leading and trailing spaces from line
            line = line.strip()
            
            # this will read the second and following rows.
            if found == True:
                # is this the last line of the matrix?
                if '/)' in line:
                    found = False
                # some vectors are separated by commas ',', remove them.
                line = line.replace(',', ' ')
                line = line.replace('/)', '')
                line = line.replace(';', '')
                rows.append( [float(i) for i in line.split()] )
                
            if line == "":
                line = "blabla"
            
            # is the line commented out?
            if (line[0] == ";" or line[0] == "!" or line[0] == "#"):
                line = "blabla"
                
            # did we find the section?
            if '['+section+']' in line:
                found_section = True
                
            # first row, if found keyword.
            if found_section:
                if line.startswith(keyword+"=") or any([line.startswith(k+"=") for k in keyword_legacy]):
                    keyword_found = keyword if line.startswith(keyword+"=") else [k for k in keyword_legacy if line.startswith(k+"=")][0]
                    
                    if not '(/' in line:
                        raise ValueError("You try to read a matrix, and we found the keyword, but it does not seem to be a matrix..")
                    
                    # remove first vct=
                    line = line.replace(keyword_found+"=", "")
                    # remove (/
                    line = line.replace('(/', '')                                        
                    # some vectors are separated by commas ',', remove them.
                    line = line.replace(',', ' ')                    
                    # next couple of line is all matrix elements
                    if not '/)' in line:
                        found = True
                    else:
                        line = line.replace('/)', '')
                        line = line.replace(';', '')
                    # this is the first row
                    rows.append( [float(i) for i in line.split()] )
        fid.close()
        
        # convert 
        matrix = np.array( rows, dtype=float )
        return matrix


    # 2022: We do no longer use the buildin ini files parser, because it has trouble 
    # with MATRIX definitions. Unfortunately, we used an incompatible syntax (I regret this very much)
    
    # -------------------------------------------------------------------------
    # # initialize parser object
    # config = configparser.ConfigParser(allow_no_value=True)
    # # read (parse) inifile.
    # config.read(inifile)

    # # use configparser to find the value
    # value_string = config.get( section, keyword, fallback='UNKNOWN')
    # -------------------------------------------------------------------------
      
    
    value_string = 'UNKNOWN'
    
    fid = open( inifile, 'r')      
    found_section = False
    
    for line in fid:
        # remove leading and trailing spaces from line
        line = line.strip()
        
        # in FORTRAN we permitted the following comment characters: ! % # ;
        line.replace('%', ';')
        line.replace('!', ';')
        line.replace('#', ';')
        
        # collapse multiple blanks into one
        line = re.sub(' +', ' ', line)
        
        # remove trailing comments (including the ';')
        if ';' in line:
            line = line[0:line.index(';')]
              
        if line == "":
            line = "blabla"
        
        # is the line commented out?
        if (line[0] == ";" or line[0] == "!" or line[0] == "#"):
            line = "blabla"
            
        # did we find the section?
        if '['+section+']' in line:
            found_section = True
            continue
        
        # if we found the section previously, and we now find a DIFFERENT one, well,
        # then we did not find the keyword
        if found_section and ('[' in line and ']' in line):
            found_section = False
            break
            
        # first row, if found keyword.
        if found_section:
            if line.startswith(keyword+"=") or any([line.startswith(k+"=") for k in keyword_legacy]):
                keyword_found = keyword if line.startswith(keyword+"=") else [k for k in keyword_legacy if line.startswith(k+"=")][0]
                # remove first vct=
                line = line.replace(keyword_found+"=", "")
                
                # this is the result...
                value_string = line
                # we're done
                break
    fid.close()
        
    
    
    # check if that worked. If not value is found, UNKNOWN is returned. if the value field
    # is empty, then ";" is returned
    if (value_string==";" or 'UNKNOWN' in value_string) and default is None:
        raise ValueError("NOT FOUND! file=%s section=%s keyword=%s" % (inifile, section, keyword) )

    if (value_string==";" or 'UNKNOWN' in value_string or value_string=='') and default is not None:
        if verbose:
            print("Returning default!")
        if not vector:
            return dtype(default)    
        else:
            return np.asarray(default)

   

    if not vector:
        if verbose:
            print(value_string)
            
        # configparser returns "0.0;" so remove trailing ";"
        if ";" in value_string:
            i = value_string.find(';')
            value_string = value_string[:i]
            
        if dtype is bool:
            if value_string.lower() in ["1", "yes", ".true.", "true"]:
                return True
            elif value_string.lower() in ["0", "no", ".false.", "false"]:
                return False
            else:
                raise ValueError("get_ini_parameter: incompatible entry for bool !")
        
        return dtype(value_string)
    else:
                       
        # remove everything after ; character
        if ";" in value_string:
            i = value_string.find(';')
            value_string = value_string[:i]
                
        # some vectors are written as vect=(/2, 3, 4/)
        value_string = value_string.replace('(/', '')
        value_string = value_string.replace('/)', '')
        
        # some vectors are separated by commas ',', remove them.
        value_string = value_string.replace(',', ' ')
        
        # you can use the strip() to remove trailing and leading spaces.
        value_string.strip()
        l = value_string.split()
        return np.asarray( [dtype(i) for i in l] )



#
def exists_ini_parameter( inifile, section, keyword ):
    """ check if a given parameter in the ini file exists or not. can be used to detect
        deprecated entries somebody removed
    """
    found_section = False
    found_parameter = False

    # read inifile
    with open(inifile) as f:
        # loop over all lines
        for line in f:
            
            # remove all comments from the file
            # remove everything after ; character
            if ";" in line:
                i = line.find(';')
                line = line[:i+1]
                
            # remove whitespace
            line = line.strip()
            if line == "":
                continue          

            # once found, do not run to next section
            if found_section and line[0] == "[":
                found_section = False

            # until we find the section
            if "["+section+"]" in line:
                found_section = True

            # only if were in the right section the keyword counts
            if found_section and keyword+"=" in line:
                found_parameter = True

    return found_parameter

#
def exists_ini_section( inifile, section ):
    """ check if a given parameter in the ini file exists or not. can be used to detect
        deprecated entries somebody removed
    """
    found_section = False

    # read jobfile
    with open(inifile) as f:
        # loop over all lines
        for line in f:
            # until we find the section
            if "["+section+"]" in line and line[0]!=";" and line[0]!="!" and line[0]!="#":
                found_section = True


    return found_section


def delete_ini_value(file, section, keyword):
    """
    delete ini value: Removes a parameter (by commenting it) from the INI file.
    """
    import bcolors
    
    found_section = False

    with open(file, 'r') as f:
        # read a list of lines into data
        data = f.readlines()
    
    # loop over all lines
    for k, line in enumerate(data):
        line = line.lstrip().rstrip()
        if len(line) > 0:
            if line[0] != ';':
                # copy line string and remove comments
                line_nocomments = line
                
                if ';' in line:
                    line_nocomments = line_nocomments[0:line.index(';')]
                    
                # is this the beginning of the section ?
                if '['+section+']' in line_nocomments:
                    found_section = True
                            
    
                    
                # do we find the keyword here?
                if keyword+'=' in line_nocomments and found_section:
                    # delete value by commenting it out
                    data[k] = ';'+line+'\n'
                    break

    # .... and write everything back
    with open(file, 'w') as f:
        f.writelines( data )                 



def replace_ini_value(file, section, keyword, new_value, warn_ifChangingNonexistingParameter=True):
    """
    replace ini value: Sets a value in an INI file. Useful for scripting of preprocessing.
    

    Parameters
    ----------
    file : string
        The INI file
    section : string
        Parameter file section.
    keyword : string
        Actual parameter to set/change.
    new_value : string
        The new value. Note we use strings here but WABBIT/FLUSI may interpret the value as number

    Returns
    -------
    None.

    """
    import bcolors
    
    found_section = False
    i = 0
    # in case we do not find the parameter
    value_old = "DID NOT EXIST YET"

    with open(file, 'r') as f:
        # read a list of lines into data
        data = f.readlines()
    
    # Simple check if input is a matrix matrix (contains (/ and /))
    is_matrix = '(/' in new_value and '/)' in new_value

    # loop over all lines
    for k, line in enumerate(data):
        line = line.lstrip().rstrip()
        if len(line) > 0:
            if line[0] != ';':
                # copy line string and remove comments
                line_nocomments = line
                
                if ';' in line:
                    line_nocomments = line_nocomments[0:line.index(';')]
                    
                # is this the beginning of the section ?
                if '['+section+']' in line_nocomments:
                    found_section = True
                            
                # add parameter to INI file - it was not there before. its
                # appended at the end of a section, right before the next section.
                # that may look ugly, but it is correct.
                if ('[' in line_nocomments and ']' in line_nocomments and not '['+section+']' in line_nocomments and found_section) or (found_section and k==len(data)) :
                    if warn_ifChangingNonexistingParameter:
                        print( bcolors.WARNING+"WARNING!"+bcolors.ENDC+" The requested parameter did not exist in the INI file - adding it "+bcolors.BLINK+bcolors.WARNING+"(check if this was not a typo!!)."+bcolors.ENDC)
                    # insert parameter
                    if is_matrix:
                        # Insert matrix lines
                        data.insert(k, keyword + '=' + new_value.split('\n')[0] + '\n')
                        for j in np.arange(1,new_value.count('\n') + 1): data.insert(k + j, new_value.split('\n')[j] + '\n')
                    else:
                        data.insert(k, keyword+'='+new_value+';\n')
                    # left section again, this is the next section already
                    break
                    
                # do we find the keyword here?
                if keyword+'=' in line_nocomments and found_section:
                    if is_matrix:
                        # remove existing matrix'
                        if '(/' in line_nocomments:
                            value_old = ''
                            if not '/)' in ''.join(data): raise ValueError("There is a matrix, but no end found. I do not want to erase the whole file so I stop here.")
                            # Remove all lines belonging to the matrix, starting from current line
                            while True:
                                line_nocomments = data[k].lstrip().rstrip()
                                value_old += line_nocomments + ' ; '
                                # Remove the line
                                del data[k]
                                # If this line contains '/)', we've reached the end of the matrix
                                if '/)' in line_nocomments: break
                        else:
                            # Remove single line that was previously there
                            del data[k]
                        
                        # Insert new matrix
                        data.insert(k, keyword + '=' + new_value.split('\n')[0] + '\n')
                        for j in np.arange(1,new_value.count('\n') + 1): data.insert(k + j, new_value.split('\n')[j] + '\n')
                    else:
                        # if they forgot the semicolon, add it
                        if not ';' in line_nocomments:
                            line_nocomments += ';'
                            
                        value_old = line_nocomments[ line_nocomments.index(keyword+"="):line_nocomments.index(";") ]
         
                        # use "line" to keep possible comments in the INI file
                        if ';' in line:
                            # The line is like "test=something;" and we replace 'test=something' by 'test=new_value'
                            line_new = line.replace(value_old, keyword+'='+new_value)
                        else:
                            # if there is no ';', then there are no comments, but we should add it at the end of the line
                            # In this case, the line is like "test=" (no ';')
                            line_new = line.replace(value_old, keyword+'='+new_value+';')
                            
                        # copy modified line to array
                        data[i] = line_new+'\n'
                    break
        i += 1

    # .... and write everything back
    with open(file, 'w') as f:
        f.writelines( data )

    # re-read from inifile to check if the substitution REALLY worked
    value_new_control = get_ini_parameter(file, section, keyword, dtype=str, matrix=is_matrix)
    # if the value is a matrix, simplify formatting for printing
    if is_matrix: 
        # Format matrix with custom options
        value_new_control = np.array2string(value_new_control, formatter={'float_kind':lambda x: "%.5g" % x}, separator=' ') # wrap long lines
        # Additional formatting to match Fortran style
        value_new_control = value_new_control.replace(']\n [', ' ; ').replace('[[', '(/ ').replace(']]', ' /)')
    
    print("changed: "+bcolors.FAIL+value_old+bcolors.ENDC+" to: "+bcolors.OKGREEN+keyword+'='+str(value_new_control)+bcolors.ENDC)
                    



#
def prepare_resuming_backup( inifile ):
    """ we look for the latest *.h5 files
        to resume the simulation, and prepare the INI file accordingly.
        Some errors are caught.
    """
    import numpy as np
    import os
    import glob
    import flusi_tools
    from insect_tools import load_t_file

    # does the ini file exist?
    if not os.path.isfile(inifile):
        raise ValueError("Inifile not found!")

    Tmax = get_ini_parameter(inifile, "Time", "time_max", float)
    dim  = get_ini_parameter(inifile, "Domain", "dim", int)

    # This code currenty only works with ACMs
    physics_type = get_ini_parameter(inifile, "Physics", "physics_type", str)

    if physics_type != "ACM-new" and physics_type != "NSPP":
        raise ValueError(bcolors.FAIL + "ERROR! backup resuming is available only for ACM or NSPP" + bcolors.ENDC)


    if dim == 2:
        state_vector_prefixes = ['ux', 'uy', 'p']
    else:
        state_vector_prefixes = ['ux', 'uy', 'uz', 'p']
    


    # if used, take care of passive scalar as well
    # these are named scalar1, scalar2, ...
    if exists_ini_parameter( inifile, 'ACM-new', 'use_passive_scalar' ):
        scalar = get_ini_parameter(inifile, 'ACM-new', 'use_passive_scalar', bool, default=False)
        if scalar:
            n_scalars = get_ini_parameter(inifile, 'ConvectionDiffusion', 'N_scalars', int, default=0)

            for i in range(n_scalars):
                state_vector_prefixes.append( "scalar%i" % (i+1) )
    if exists_ini_parameter( inifile, 'NSPP', 'use_passive_scalar' ):
        scalar = get_ini_parameter(inifile, 'NSPP', 'use_passive_scalar', bool, default=False)
        if scalar:
            n_scalars = get_ini_parameter(inifile, 'ConvectionDiffusion', 'N_scalars', int, default=0)

            for i in range(n_scalars):
                state_vector_prefixes.append( "scalar%i" % (i+1) )


    # if used, take care of time statistics as well
    # we have to extract their names and set 'read_from_files_time_statistics' to 1
    time_statistics = False
    if exists_ini_parameter( inifile, 'Time-Statistics', 'time_statistics' ):
        time_statistics = get_ini_parameter( inifile, 'Time-Statistics', 'time_statistics', bool, default=False)
        if time_statistics:
            n_time_stats = get_ini_parameter( inifile, 'Time-Statistics', 'N_time_statistics', int, default=0)

            time_statistics_names = get_ini_parameter( inifile, 'Time-Statistics', 'time_statistics_names', str, vector=True, default=[])
            if n_time_stats != len(time_statistics_names):
                raise ValueError("Something is wrong: N_time_statistics=%i, but only %i names!" % (n_time_stats, len(time_statistics_names)) )
        
            # append those names to the list of state vector prefixes
            for name in time_statistics_names: state_vector_prefixes.append( name )



    # find list of H5 files for first prefix.
    files = glob.glob( state_vector_prefixes[0] + "*.h5" )
    files.sort()

    if not files:
        raise ValueError( "Something is wrong: no h5 files found for resuming" )
        
    # first, we try the latest snapshots (obviously)
    # it can happen (disk quota) that the code cannot complete writing this backup.
    index = -1
    timestamp = flusi_tools.get_timestamp_name( files[index] )
    t0 = float(timestamp) / 1e6
    
    # is this complete ? 
    snapshot_complete = True
    for prefix in state_vector_prefixes:
        if not os.path.isfile( prefix + '_' + timestamp + '.h5'):
            snapshot_complete = False
            print('For snapshot %s we did not find %s!! -> trying another snapshot' % (timestamp, prefix))
            break
    
    # if not, we try the second latest, if it exists
    if not snapshot_complete:
        if len(files) >= 2:
            index = -2
            timestamp = flusi_tools.get_timestamp_name( files[index] )
            t0 = float(timestamp) / 1e6
            
            snapshot_complete = True
            for prefix in state_vector_prefixes:
                if not os.path.isfile( prefix + '_' + timestamp + '.h5'):
                    snapshot_complete = False
                    print('For snapshot %s we did not find all required input files!! -> trying another snapshot' % (timestamp))
                    break
            
        else:
            raise ValueError("We did not find a complete snapshot to resume from...you'll have to start over.")
   
    # if we still were unable to resume...well, then its time to give up (if both snapshots are incomplete, you may have forgotten
    # to save enough data, simply)
    if not snapshot_complete:
        raise ValueError("We did not find a complete snapshot to resume from (tried -1 and -2)...you'll have to start over.")

    print('Latest file is:           ' + files[index])    
    print('Latest file is at time:   %f' % (t0))

    # if we find the dt.t file, we now at what time the job ended.
    # otherwise, just resume the latest H5 files
    if os.path.isfile('dt.t'):

        d = load_t_file('dt.t')
        t1 = d[-1,0]
        print('Last time stamp in logs is: %f' % (t1))

        # time check when resuming a backup
        if t0 > t1:
            print( "Something is wrong: the latest H5 file is at LATER time than the log files. Is this the right data?" )

        if t0 < 1.0e-6:
            print("Something is wrong: the latest H5 file is almost at t=0. That means no backup has been saved?" )

        if t1 > t0:
            print('Warning: the latest H5 file is younger than the last entry in the log: we will have to compute some times twice.')

        if abs(t1-t0) < 1.0e-4:
            print('Good news: timestamp in H5 file and time in log file match!')

        if t1 >= 0.9999*Tmax or t0 >= 0.9999*Tmax:
            raise ValueError( "Something is wrong: the run seems to be already finnished!" )

    # check if all required input files exist
    for prefix in state_vector_prefixes:
        if not os.path.isfile( prefix + '_' + timestamp + '.h5'):
            raise ValueError( "file not found!!!! " + prefix + '_' + timestamp + '.h5' )


    # create the string we will put in the ini file
    infiles_string = ""
    for prefix in state_vector_prefixes:
        infiles_string += prefix + '_' + timestamp + '.h5' + ' '

    # remove trailing space:
    infiles_string = infiles_string.strip()
    # add colon
    infiles_string += ';'
    # information (debug)
    print(infiles_string)

    f1 = open( inifile, 'r')
    f2 = open( inifile+'.tmptmp', 'w')
    section, okay1, okay2, okay3 = '', False, False, not time_statistics

    for line in f1:
        # remove trailing space:
        line_cpy = line.strip()

        # extract section name
        if line_cpy.startswith('[') and line_cpy.endswith(']'):
            section = line_cpy[1:-1]

        if 'read_from_files=' in line_cpy and section == 'Physics' and line_cpy[0] != ";":
            line = "read_from_files=1;\n"
            okay1 = True

        if 'input_files=' in line_cpy and section == 'Physics' and line_cpy[0] != ";":
            line = "input_files=" + infiles_string + "\n"
            okay2 = True

        if time_statistics and 'read_from_files_time_statistics=' in line_cpy and section == 'Time-Statistics' and line_cpy[0] != ";":
            line = "read_from_files_time_statistics=1;\n"
            okay3 = True

        f2.write( line )

    f1.close()
    f2.close()

    if okay1 and okay2 and okay3:
        os.rename( inifile+'.tmptmp', inifile )

#
def find_WABBIT_main_inifile(run_directory='./', verbose=False):
    """
    find_WABBIT_main_inifile: In a folder, there are usually several INI files,
    one of which describes the simulation (this is the main one) and others (wing shape, etc).
    This routine figures out the main INI file in a folder.

    Parameters
    ----------
    run_directory : string
        Path of the simulation

    Raises
    ------
    ValueError
        If none is found, error is raised.

    Returns
    -------
    inifile : TYPE
        If found, this is the main INI file.

    """
    import glob
    
    found_main_inifile = False
    
    inifile_return = ""
    

    for inifile in glob.glob( run_directory+"/*.ini" ):
        # if we find both sections, we likely found the INI file
        if exists_ini_section(inifile, 'Blocks') and exists_ini_section(inifile, 'Domain') and exists_ini_section(inifile, 'Time'):
            found_main_inifile = True
            inifile_return = inifile
            if verbose:
                print('Found simulations main INI file: '+inifile)
            
        if inifile!=inifile_return and exists_ini_section(inifile, 'Blocks') and exists_ini_section(inifile, 'Domain') and exists_ini_section(inifile, 'Time') and found_main_inifile:
            print(inifile_return)
            print(inifile)
            raise ValueError("We found more than one main ini file, you'll need to decide manually which one to use.")
        
            
        
    if not found_main_inifile:
        print(run_directory)
        print(glob.glob( run_directory+"/*.ini" ))
    
        raise ValueError("Did not find simulations main INI file - unable to proceed")

    return inifile_return



def insect_INI_migration(file):
    import os
    
    geometry   = get_ini_parameter( file, 'VPM', 'geometry', str, default='default')
    geometries = get_ini_parameter( file, 'VPM', 'geometries', str, default='default')
    
    if "Insect".lower() not in geometry.lower() and "Insect".lower() not in geometries.lower():
        raise ValueError("This INI file does not seem to concern an Insect simulation.")
    
    # root_folder = os.path.dirname(file)+'/'        
    # if root_folder == '/':
    #     root_folder = './'
    
    print("""~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Note: the best way to migrate an older INI file is to use the current template
shipped with the code, and start from that. This way, comments find their way
into the INI file. This migration assistant fixes some deprecations, but the INI
file will not be as pretty. It won't add comments.
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~\n\n\n""")
    
    section = "Insects" # because we can also have Insect1 Insect2 etc....
    
    if exists_ini_parameter(file, section, "WingShape"):
        print("INIfile contains old parameter WingShape")
        value = get_ini_parameter(file, section, "WingShape", str)
        replace_ini_value(file, section, "WingShapeR", value, False)
        replace_ini_value(file, section, "WingShapeL", value, False)
        delete_ini_value(file, section, "WingShape")
        
    if exists_ini_parameter(file, section, "WingShape2"):
        print("INIfile contains old parameter WingShape2")
        value = get_ini_parameter(file, section, "WingShape2", str)
        replace_ini_value(file, section, "WingShape2R", value, False)
        replace_ini_value(file, section, "WingShape2L", value, False)
        delete_ini_value(file, section, "WingShape2")
        
    for wing, wing_side in zip(['right', 'left'], ['RightWing','LeftWing']):  
        wing_motion = get_ini_parameter( file, section, 'FlappingMotion_'+wing, str, default='UNKNOWN')
        
        if wing_motion == "from_file":
            print('   FlappingMotion_'+wing+" = "+wing_motion)
            infile = get_ini_parameter( file, section, "infile", str, default='UNKNOWN')            
            replace_ini_value( file, section, 'FlappingMotion_'+wing, 'from_file::'+infile)
            
    for wing, wing_side in zip(['right2', 'left2'], ['RightWing2','LeftWing2']):  
        wing_motion = get_ini_parameter( file, section, 'FlappingMotion_'+wing, str, default='UNKNOWN')
        
        if wing_motion == "from_file":
            print('   FlappingMotion_'+wing+" = "+wing_motion)
            infile = get_ini_parameter( file, section, "infile2", str, default='UNKNOWN')            
            replace_ini_value( file, section, 'FlappingMotion_'+wing, 'from_file::'+infile)
            
    delete_ini_value(file, section, 'infile')
    delete_ini_value(file, section, 'infile2')
    delete_ini_value(file, section, 'L_chord')
    delete_ini_value(file, section, 'L_span')
    
    print("Done !")         
        
