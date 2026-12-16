# Reconstructing Pose Paths and Assessing Endpoint Loads in Robot-Assisted Leg Motion

A bench study of path and timing selection for individual mechanical conditions

## Abstract

A robot rigidly attached to the shank must accommodate changes in orientation as the leg moves. Redistributing speed along a path also changes the time spent at each load, even when total duration is fixed. We investigated how these two effects influence the design and interpretation of a bench comparison. We extracted spatial poses from two demonstrations, evaluated four smoothing strengths on both, and examined tracking and measurement continuity in separate unloaded and static recordings. We propose selecting a complete pose path and two timing parameters for each mechanical condition. Phase averages weighted by time and by path progress serve different purposes in this comparison. The two demonstrations differed in maximum height by 88.00 mm. The lowest roughness within the same edit budgets occurred at strengths of 1 and 10, respectively. On the later demonstration, a strength of 10 reduced the integrated squared second derivative of position to 10.43% of its value for an unregularized spline. The largest position edit was 1.5505 mm and the largest sampled orientation edit was 0.4106°. In a separate 90 s unloaded run, the root mean square position error was 1.5385 mm. Two gaps longer than 240 ms precluded a complete load estimate. An analytical example showed that two time-based measures could rank the same timing profiles differently. These results establish the scope of the geometric and acquisition checks. Dynamic load reduction and the value of tailoring a trajectory to a mechanical condition remain open experimental questions.

**Keywords**  assisted leg motion, pose demonstration, path smoothing, time parameterization, endpoint wrench, condition-specific adaptation

## 1 Introduction

A robot can traverse a high-load posture more quickly or follow a different route that avoids it. Either change may reduce the average force measured during an assisted leg raise. The first redistributes exposure along a path. The second changes the poses visited. Lowering the lift height or ending the movement early can also reduce the measured force by reducing the task itself. These mechanisms require separate tests.

Control strategies for robotic movement training span position tracking and physical interaction [1]. Zhao and colleagues studied training path optimization for a rehabilitation robot [2]. Losey and O’Malley used physical interaction to deform reference trajectories [3]. In wearable assistance, Zhang et al. and Ding et al. used individual responses to tune assistance profiles and timing [4,5]. Extending this idea to a bench apparatus requires an outcome that the apparatus can measure and a task that remains comparable across trials. A rigid shank attachment adds a geometric constraint. At the same position, a change in tool orientation can alter the motion imposed on the linkage.

Comfort motivates the effort to reduce unnecessary loads. Studies of rehabilitation interfaces have measured cuff pressure and pain ratings, and studies of robotic guidance have elicited participants’ perceptions of movement [6,7]. A resultant wrench at the robot endpoint cannot identify a local pressure distribution or a person's experience. We therefore study adaptation to reproducible mechanical conditions and define the endpoint in terms of measured force and moment.

We first ask whether two recorded demonstrations support a direct comparison of path shapes. We then quantify the trade-off between smoothing and preservation of pose landmarks. To assess how timing affects interpretation, we derive load measures with distinct weighting rules and compare them on a known function. Separate bench recordings test tracking and acquisition quality. We also specify an independent comparison that could establish whether a condition benefits from its own selected trajectory.

## 2 Apparatus and recordings

### 2.1 Mechanical coupling and observations

The apparatus comprises a ROKAE XMC12-R1300-W7G3B4 arm, a fixed hip base, and a mechanical leg with movable hip and knee joints. A rigid fixture connects the arm to the shank near the knee. The recorded controller and software development kit versions were 3.2.1 and 0.7.0. The robot interface provides pose in the base frame, joint state, and six wrench components. A separate TwinCAT ADS interface reads process data from the leg drives. The demonstration files lack synchronous leg angles. The exact coupling and drive state during each recording cannot be established from pose data alone.

Table 1. Origin and use of each record

| Record | Source and condition | Analysis |
|---|---|---|
| Analytical references | Polynomial motions with prescribed endpoints or scalar displacement | Provenance only |
| U, 22 Nov | Position from a 15 Nov demonstration, trimmed, closed, refitted and retimed to 90 s with fixed orientation | One unloaded run |
| S, 22 Nov | Stationary robot with the leg attached | Raw wrench, no motion commands |
| J, 22 Nov | Separate static acquisition with a leg data timeout | Duration before failure |
| D1 and D2, 28 Nov | Two complete hand-guided pose recordings | Geometry and smoothing of both |

All dates refer to 2026. U, S, J, D1 and D2 were separate sessions. A further 266-state recording contained no appreciable spatial motion. Demonstration timestamps served to detect interruptions. The timing of a future trial is specified separately. A complete trial is the experimental unit. Samples within a trial contribute to its outcome.

### 2.2 Tracking and data integrity

We used the scheduled time origin from the robot log and linearly interpolated the planned position at each valid state timestamp. The position error was the Euclidean distance between feedback and the reference. We fitted neither a time offset nor a position correction. The angle of the relative rotation quantified orientation error. We checked actual dispatches, measured states and wrench samples separately.

We assigned each wrench sample the midpoint of its host query interval. Valid samples had to bracket both endpoints of the analysis interval. We retained all interior samples and checked the 50 ms gap limit configured for U. Invalid samples, excessive gaps or an unconfirmed acquisition shutdown disqualified the load record. We report the raw magnitudes in S separately. The static observation provides neither an unloaded bias estimate nor between-trial repeatability.

## 3 Path reconstruction and condition-specific selection

### 3.1 Geometry of a demonstrated pose path

Path $j$ comprises a position $p_j$ and a rotation matrix $R_j$. A shared progress variable advances both. The timing parameters $\theta$ control the rate of advancement. This separation follows work on time parameterization along a given path [8,9]. Here the comparison holds total duration fixed.

$$G_j(u)=(p_j(u),R_j(u)),\qquad G_{\mathrm{ref}}(t)=G_j\!\left(u(t;\theta)\right),\quad 0\leq u\leq 1 \tag{1}$$

Invalid states, sequence discontinuities or gaps exceeding 100 ms split the record. No fit crosses an interruption. We retained a pose when its translation from the last retained pose reached 1 mm or its relative rotation reached 0.5°. We also preserved the endpoints. Let $\alpha_i$ be the angle of the relative rotation between consecutive retained poses. The scales $\delta_p=1$ mm and $\delta_R=0.5^\circ$ define the mixed progress coordinate.

$$d_i^2=\frac{\|p_{i+1}-p_i\|^2}{\delta_p^2}+\frac{\alpha_i^2}{\delta_R^2},\qquad u_i=\frac{\sum_{k<i}d_k}{\sum_kd_k} \tag{2}$$

We applied the same regularization problem separately to position and to the rotation vectors $v_i=\log(R_0^\top R_i)$ relative to the first orientation. In Eq. (3), $y_i$ denotes either observation. The nonuniform second-difference operator $D_2$ is scaled by the squared median progress step. The anchor set $\mathcal A$ fixes the full pose at the two endpoints, at every coordinate extremum and at the largest angular excursion from the start.

$$\min_z \sum_i\|z_i-y_i\|^2+\lambda\|D_2z\|^2,\qquad z_a=y_a\quad(a\in\mathcal A) \tag{3}$$

Natural cubic splines interpolate the regularized nodes. The rotation follows $R_0\exp(v(u))$, using the rotation vector convention for the logarithm and exponential. The excursions in both records stayed well below a half turn, permitting one local chart. We measured edits relative to a position polyline and piecewise spherical linear interpolation of orientation. For each interval we checked the endpoints and the stationary points of the squared position deviation. The rotation check used the union of all source nodes and 20,001 uniformly spaced progress values.

We quantify positional roughness by integrating the squared second derivative at fixed parameterization. A cubic spline has a linear second derivative on each interval, so this integral can be evaluated exactly for the fitted polynomial pieces.

$$H_\lambda=\int_0^1\|p_\lambda''(u)\|^2\,du,\qquad h_\lambda=100\,H_\lambda/H_0 \tag{4}$$

We varied $\lambda$ over 0, 1, 10 and 100 with the anchors and sampling scales fixed. The geometric edit budgets were 2 mm in position, 0.5° in angle and 0.1 mm in coordinate envelope expansion. $H_\lambda$ depends on the parameterization. It measures geometric roughness on this grid and provides no physical acceleration or joint limit guarantee.

### 3.2 Varying shape and timing under a common task

Each candidate shape is a complete pose path. Eligible paths must satisfy common tolerances at the start, elevated pose, reach landmark and end. Intermediate poses may differ. Where joint excursion is part of the task, an independent joint record must verify it. An open path describes a single action. Returning to the next start requires a separately reviewed and logged motion.

For a fixed duration $T$, we integrate a nonnegative density to construct a progression law.

$$w(\tau)=\tau^2(1-\tau)^2\exp\{\theta_1(2\tau-1)+\theta_2(6\tau^2-6\tau+1)\}\\u(t;\theta)=\frac{\int_0^{t/T}w(s)\,ds}{\int_0^1w(s)\,ds},\quad \tau=t/T \tag{5}$$

The first parameter shifts progression between the earlier and later parts of the movement. The second adjusts the middle relative to both ends. At the origin of parameter space the clock is $10\tau^3-15\tau^4+6\tau^5$. For finite parameters, progress increases strictly in the interior and has zero first and second derivatives at the endpoints. No phase pause is prescribed. Translational speed still depends on the path derivatives.

$$\dot p=p_j'(u)\dot u,\qquad \ddot p=p_j''(u)\dot u^2+p_j'(u)\ddot u \tag{6}$$

A candidate also requires checks of angular motion, inverse kinematics along a continuous branch, joint rates and accelerations, workspace and compatibility with the leg mechanism. We evaluated the clock numerically. Execution with varying orientation under rigid coupling remains unverified.

### 3.3 Time exposure and progress-weighted load

A load comparison requires a common wrench origin and coordinate frame, verified tool compensation and an independently measured bias without contact. Let $q$ denote either corrected force magnitude $f$ or moment magnitude $m$. For lift, reach and return, define $T_k=t_k-t_{k-1}$ and $\xi_k=(u-u_{k-1})/(u_k-u_{k-1})$. Equation (7) gives the two phase root mean square (RMS) measures.

$$Q_{t,k}^2=\frac{1}{T_k}\int_{t_{k-1}}^{t_k}q(t)^2\,dt,\qquad Q_{\xi,k}^2=\int_{t_{k-1}}^{t_k}q(t)^2\,d\xi_k(t) \tag{7}$$

Time weighting gives greater weight to regions occupied for longer. When the load on a fixed path depends only on progress, retiming leaves the progress measure invariant. In physical motion, inertia, friction and tracking error may change the load itself. Equal fractional progress across different paths need not correspond to equal joint configurations.

$$Q_{\mathrm{whole}}^2=\sum_{k=1}^3\frac{T_k}{T}Q_{t,k}^2,\qquad \bar Q_\nu=\frac{1}{3}\sum_{k=1}^3Q_{\nu,k} \tag{8}$$

The first expression in Eq. (8) pools squared loads over the whole trial. The second averages the three phase RMS values equally. Applying the latter to force and moment and fixing positive scales $s_F$ and $s_M$ before screening gives a dimensionless score.

$$L_\nu=\frac{1}{2}\left(\frac{\bar F_\nu}{s_F}+\frac{\bar M_\nu}{s_M}\right),\qquad \nu\in\{t,\xi\} \tag{9}$$

We propose $L_t$ for selection and report $L_\xi$ alongside phase values in physical units, whole-trial RMS and observed peaks. Independent protective limits apply throughout the trial. Trapezoidal integration uses the original wrench samples, with interpolation only at bracketed phase boundaries. Progress comes from the scheduled clock after a tracking check. This avoids assigning a return sample to the outbound branch near an intersection.

### 3.4 Selection within a condition and independent confirmation

We propose crossing two eligible paths, A and B, with a reference clock and two clocks that perturb different timing parameters. Both conditions use the same six candidates $\mathcal C$. Task completion, joint boundaries, tracking, peak limits, acquisition integrity and normal shutdown are prerequisites for a valid observation. Failed attempts count toward the budget and carry no load label. Once screening is complete, the candidate with the lowest mean absolute score is selected for each condition $c$.

$$\hat x_c=\underset{x\in\mathcal C}{\mathrm{arg\,min}}\ \bar L^{\mathrm{screen}}_{t,c}(x),\qquad x=(j,\theta_1,\theta_2) \tag{10}$$

We fix a common reference $x_0$ before screening. After freezing the two recommendations, we compare the common reference, the local recommendation and the recommendation from the other condition in fresh trials. For paired block $b$ within condition $c$, with $c$ equal to 1 or 2, we define two contrasts.

$$B_{c,b}=L_{t,c,b}(x_0)-L_{t,c,b}(\hat x_c),\qquad D_{c,b}=L_{t,c,b}(\hat x_{3-c})-L_{t,c,b}(\hat x_c) \tag{11}$$

A positive $B$ favors the local selection over the common reference. A positive $D$ favors it over the recommendation transferred from the other condition. Identical recommendations leave no distinct transfer comparison. Each distinct program runs once per block. We report paired differences, their median and range. With few blocks these are descriptive estimates.

A larger library could motivate a Gaussian process for residuals from each path's reference score. One possible covariance is the product of a categorical indicator and a Matérn kernel [10,11].

$$k(x,x')=\mathbf{1}_{j=j'}\sigma^2(1+\sqrt{5}r+5r^2/3)e^{-\sqrt{5}r},\quad r^2=\sum_{d=1}^2\frac{(\theta_d-\theta_d')^2}{\ell_d^2} \tag{12}$$

Here $r$ measures standardized distance in timing space only. The corresponding path baseline must be restored before comparing predicted absolute scores. Expected improvement could rank eligible candidates for the next trial, subject to a comparison with simple selection under the same attempt budget. No physical trial in this study was selected by such a model.

## 4 Results

### 4.1 The demonstrations differed in both pose and task extent

The two continuous recordings lasted 366.74 s and 193.14 s. Applying the same spatial sampling rule yielded 2,629 and 2,502 poses, respectively. Table 2 summarizes the retained nodes. Starting poses differed by 22.60 mm and 10.44°, and final poses by 21.23 mm and 9.76°. D2 reached 88.00 mm higher and 54.29 mm farther along the base Y axis. A direct load comparison would therefore confound shape with task extent.

Table 2. Spatial characteristics of the two demonstrations

| Measure | D1 | D2 |
|---|---:|---:|
| Valid source states | 45,790 | 24,143 |
| Maximum Z coordinate (mm) | 767.00 | 855.00 |
| Maximum Y coordinate (mm) | 810.66 | 864.95 |
| Position polyline length (m) | 3.2502 | 3.0306 |
| RMS distance to best-fit plane (mm) | 59.25 | 50.11 |
| Maximum rotation from start (°) | 53.00 | 49.32 |

![Figure 1. Position projected onto YZ and rotation from the starting orientation. The circle and square mark maximum Z and Y on D2. Each path uses its own progress coordinate.](figures/demonstrations_en.png)

The RMS orthogonal distance of D2 from its least-squares plane was 50.11 mm with equal weights on retained nodes. For two ideal parallel revolute axes and a point fixed to the shank, the point would trace a planar path. This discrepancy motivates checking joint axes, fixture geometry, frame definitions and the actual coupling during teaching. The pose log cannot distinguish these explanations.

### 4.2 Smoothing traded geometric fidelity for regularity

The highest and farthest Y poses of D2 occurred at progress 0.33661 and 0.51869. Height fell by 120.82 mm between them. Reconstruction retained that descent and a distinct return branch. The endpoint separation remained 21.23 mm and 9.76°. Nine anchors preserved complete poses.

Table 3. Smoothing sensitivity relative to the unregularized spline of each path

| Path and strength | Max. position edit (mm) | Max. angle edit (°) | Expansion (mm) | Relative roughness (%) | Budget |
|---|---:|---:|---:|---:|---|
| D1   0 | 0.2386 | 0.0862 | 0.0788 | 100.00 | Met |
| D1   1 | 0.8738 | 0.3137 | 0.0666 | 11.82 | Met |
| D1   10 | 2.2097 | 0.6036 | 0.0596 | 4.66 | Exceeded |
| D1   100 | 4.2575 | 0.8287 | 0.1315 | 1.85 | Exceeded |
| D2   0 | 0.2444 | 0.0686 | 0.0302 | 100.00 | Met |
| D2   1 | 0.8181 | 0.2096 | 0.0164 | 22.39 | Met |
| D2   10 | 1.5505 | 0.4106 | 0.0135 | 10.43 | Met |
| D2   100 | 2.7354 | 0.7840 | 0.0166 | 4.41 | Exceeded |

At zero regularization the interpolating spline can still depart from the source polyline between knots. For D1 we checked orientation at 22,628 points. A strength of 10 exceeded both the position and angle budgets on D1, where 1 gave the lowest admissible roughness. For D2 the corresponding setting was 10. Its estimated length was 2.9523 m, and the exported representation contained 4,008 poses. A strength of 100 further reduced roughness but exceeded both the position and angle budgets. The two examples favor selecting the strength for each path under common edit budgets.

![Figure 2. Position and orientation edits on D2 at strength 10. Horizontal dashed lines mark the edit budgets. Dotted lines mark phase boundaries. The orientation maximum was sampled at 22,501 points.](figures/edits_en.png)

### 4.3 Tracking and acquisition continuity

During U, 4,501 targets were dispatched over 90 s, with 11,248 valid states in the motion interval. The RMS, 95th percentile and maximum position errors were 1.5385, 2.5471 and 2.9748 mm, respectively. Axis RMS errors were 0.2730, 0.5117 and 1.4250 mm for X, Y and Z. The Z component accounted for 85.79% of the summed squared error. Maximum orientation error relative to the fixed target was 0.1668°.

![Figure 3. Position error and intervals between consecutive wrench query midpoints during U. Both long intervals exceeded the configured 50 ms threshold shown by the dashed line.](figures/tracking_en.png)

Wrench gaps of 242.19 and 245.73 ms began at 20.024 and 29.609 s. Normal shutdown of the wrench process was unconfirmed. We retained U for tracking only. In S, 501 valid wrench readings spanned 10.0134 s with a maximum midpoint interval of 29.67 ms and no motion commands. In J, the leg interface accepted 219 frames spanning 0.4783 s before a freshness timeout. S and J cannot be combined into a synchronized observation.

Table 4. Raw world-frame wrench magnitudes in the stationary session S

| Magnitude | Sample mean | Sample SD | Time RMS | Maximum |
|---|---:|---:|---:|---:|
| Force (N) | 12.6245 | 0.5113 | 12.6342 | 14.4293 |
| Moment (N·m) | 2.0489 | 0.6183 | 2.1401 | 3.7884 |

The static readings may include gravity, support, mounting effects and sensor bias. The standard deviations describe variation within one recording. Estimating repeatability across trials requires separate repetitions.

### 4.4 An analytical control for timing effects

We held a dimensionless load function $q(u)=1+3u^2$ fixed and varied the clock at 100,001 equally spaced times, using the two landmarks of D2. This numerical control has no measured force input. Integrating the squared function gives an independent reference for each phase.

$$A(u)=u+2u^3+\tfrac{9}{5}u^5,\qquad Q_{\xi,k}^2=\frac{A(u_k)-A(u_{k-1})}{u_k-u_{k-1}} \tag{13}$$

Table 5. RMS values for the same dimensionless load function. The last two columns weight phases equally

| Timing pair | Whole trial, time | Phase mean, time | Phase mean, progress |
|---|---:|---:|---:|
| (0, 0) | 2.4662 | 1.9790 | 1.8466 |
| (−1, 0) | 2.6740 | 2.0047 | 1.8466 |
| (1, 0) | 2.2673 | 1.9591 | 1.8466 |
| (0, −1) | 2.5287 | 2.0083 | 1.8466 |
| (0, 1) | 2.3845 | 1.9404 | 1.8466 |

![Figure 4. Progress under three timing profiles and the resulting measures for five parameter pairs. All profiles use the same dimensionless function of progress.](figures/timing_en.png)

The peak was 4 in every case. Each progress-weighted phase RMS agreed with the analytical value to within $10^{-8}$. Whole-trial time RMS favored (1, 0). Averaging phase time RMS equally favored (0, 1). The choice of aggregation alone changed the ranking.

## 5 Discussion

### 5.1 Implications of the recorded geometry

D2 descended substantially as the endpoint advanced from its highest pose. The return branch involved a larger orientation excursion than the initial lift. Replacing the reach with a horizontal line or fixing orientation throughout would change the motion imposed at the rigid coupling. Fixing complete landmark poses limits such edits but does not establish compatibility between landmarks. The open action and the reset each need verification in the actual mounting.

Reduced roughness concerns the geometry under one parameterization. Local reversals, closely spaced nodes and the clock can still produce high accelerations. Both translational and rotational derivatives require evaluation over the complete path. Continuous shape deformation would additionally require calibrated joint angles, axis locations and fixture transforms to generate position and orientation from a common mechanism model.

### 5.2 What would a lower score establish?

A smaller time score with a similar progress score is consistent with less time spent at high loads. When both scores decrease, task extent, speed, calibration and peaks still need examination. A difference in mean load between two conditions alone cannot establish the value of tailoring. The stronger test is whether a frozen local choice improves on the common reference and on the choice transferred from the other condition.

The six screening trials within a condition also allow restricted selection over shapes at reference timing or over timings on the reference shape. Since the joint set contains both subsets, its best screening value can only tie or improve on their minima. An advantage over either restricted strategy requires fresh confirmation of its distinct winner. A small exhaustive grid cannot establish the sample efficiency of a surrogate model.

### 5.3 Limitations

The evidence comprises two demonstrations, one unloaded tracking trial, one static wrench observation and one interrupted leg acquisition. No complete dynamic trial with the leg attached entered the analysis. The wrench origin, active tool compensation and leg joint mapping remain to be verified. The current measurements do not isolate gravity, drive support, friction or fixture reactions. They also provide no subjective comfort rating. Repeatability across trials, stability across days and transfer between mechanical conditions remain unresolved.

## 6 Conclusion

Two hand-guided recordings differed measurably in initial pose and task extent. The smoothing strength that minimized positional roughness within fixed geometric edit budgets differed between recordings. The unloaded trial demonstrated why tracking and wrench continuity warrant separate checks. An analytical control showed that whole-trial and equally weighted phase measures can favor different clocks. Dynamic trials with the leg attached are needed to test load reduction. A crossed comparison of frozen recommendations can then distinguish a broadly useful program from one that benefits a specific condition.

**Data and study population**  The study used mechanical bench records and numerical examples. No human participants were enrolled. The study materials include session provenance, source file checksums, analysis code and aggregate results.

## References

[1] Marchal-Crespo L, Reinkensmeyer DJ. Review of control strategies for robotic movement training after neurologic injury. Journal of NeuroEngineering and Rehabilitation. 2009, 6, 20. doi:10.1186/1743-0003-6-20

[2] Zhao L, Zhang Y, Yin Z. Training path optimization method of a moveable multifunction rehabilitation robot. IEEE Robotics and Automation Letters. 2023, 8(3), 1651–1658. doi:10.1109/LRA.2023.3241860

[3] Losey DP, O’Malley MK. Trajectory deformations from physical human–robot interaction. IEEE Transactions on Robotics. 2018, 34(1), 126–138. doi:10.1109/TRO.2017.2765335

[4] Zhang J, Fiers P, Witte KA, et al. Human-in-the-loop optimization of exoskeleton assistance during walking. Science. 2017, 356(6344), 1280–1284. doi:10.1126/science.aal5054

[5] Ding Y, Kim M, Kuindersma S, Walsh CJ. Human-in-the-loop optimization of hip assistance with a soft exosuit during walking. Science Robotics. 2018, 3(15), eaar5438. doi:10.1126/scirobotics.aar5438

[6] Nam Y, Yang S, Kim J, et al. Quantification of comfort for the development of binding parts in a standing rehabilitation robot. Sensors. 2023, 23(4), 2206. doi:10.3390/s23042206

[7] Luciani B, Poggensee KL, Vallery H, et al. The impact of gait pattern personalization on the perception of rigid robotic guidance: a pilot user experience evaluation. Frontiers in Robotics and AI. 2026, 13, 1937649. doi:10.3389/frobt.2026.1937649

[8] Bobrow JE, Dubowsky S, Gibson JS. Time-optimal control of robotic manipulators along specified paths. The International Journal of Robotics Research. 1985, 4(3), 3–17. doi:10.1177/027836498500400301

[9] Pham H, Pham QC. A new approach to time-optimal path parameterization based on reachability analysis. IEEE Transactions on Robotics. 2018, 34(3), 645–659. doi:10.1109/TRO.2018.2819195

[10] Rasmussen CE, Williams CKI. Gaussian Processes for Machine Learning. Cambridge, MA, MIT Press, 2006. doi:10.7551/mitpress/3206.001.0001

[11] Shahriari B, Swersky K, Wang Z, et al. Taking the human out of the loop: a review of Bayesian optimization. Proceedings of the IEEE. 2016, 104(1), 148–175. doi:10.1109/JPROC.2015.2494218
