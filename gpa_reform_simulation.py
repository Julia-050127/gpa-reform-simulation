import numpy as np
from scipy.stats import norm
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.interpolate import UnivariateSpline

# ==================== Parameters ====================
student_size = 40000
delta_list = [0.01, 0.1]
# Parameters of the target normal distribution for course grades.
# avg_grades[0] is the easy-course mean; avg_grades[1] is the hard-course mean.
avg_grades = [3.85, 3.65]   
sigma = [0.2, 0.3]        
difficulties = [(4.0 - avg) for avg in avg_grades]
k_1 = 1

score_hard = [0] * student_size
score_easy = [0] * student_size

# Prospect-theory parameters.
lambda_val = 2.701
alpha_val = 0.972
beta_val = 1.456
gamma_gain = 0.638
gamma_loss = 0.687

# Knowledge-utility parameters.
alpha_knowledge = 0.5
knowledge = 2.016
cost = 14.565

# Weight assigned to perceived GPA utility.
gpa_weight = 1
grade_levels = np.array([4.0, 3.6, 3.3, 3.0, 2.6, 2.3, 2.0, 1.6, 1.3, 0.0])
course_credit = 3

# ==================== Student class ====================
class Student:
    def __init__(self, sid, ability, prev_GPA, prev_credits):
        self.id = sid
        self.ability = ability
        self.prev_GPA = prev_GPA
        self.prev_credits = prev_credits
        
        # 1. Effort-cost coefficient (theta).
        self.theta = cost / ability
        
        # 2. Draw reference-point noise once for each reporting regime.
        self.epsilon_0 = np.random.normal(0, 0.1307)
        self.epsilon_1 = np.random.normal(0, 0.1027)

        # 3. Compute the baseline reference point once to initialize omega.
        ref_base = self.get_reference_point(0)
        self.omega = knowledge * (ability / ref_base)
        
        # Store raw and final course scores.
        self.raw_score = 0
        self.final_score = 0
    
    # Generate raw scores within the Student class.
    def generate_raw_score(self, course_idx):
        """Generate a raw score from ability, course difficulty, and noise."""
        course_std = sigma[course_idx]                
        noise = np.random.normal(0, course_std)
        # Raw score = ability - difficulty + random noise.
        self.raw_score = np.clip(self.ability - difficulties[course_idx] + noise, 0.0, 4.0)
        return self.raw_score
        
    def get_reference_point(self, delta_idx):
        """Return the psychological reference point for the reporting regime."""
        if delta_idx == 0:
            return 0.4092 * self.ability + 2.2557 + self.epsilon_0
        else:
            return 0.3031 * self.ability + 2.6564 + self.epsilon_1

    def prospect_value(self, x):
        if x >= 0:
            return x ** alpha_val
        else:
            return -lambda_val * ((-x) ** beta_val)
        
    def probability_weight(self, p, is_loss=False):
        if p <= 0: return 0
        if p >= 1: return 1
        g = gamma_loss if is_loss else gamma_gain
        return (p ** g) / ((p ** g + (1 - p) ** g) ** (1 / g))
    
    
    def simulate_grade_discrete(self, course_idx):
        raw = self.generate_raw_score(course_idx)
    
        self.final_score = raw
        return raw
    

    def utility(self, delta_idx, course_idx):
        """Calculate course utility using prospect theory."""
        delta = delta_list[delta_idx]
        ref_point = self.get_reference_point(delta_idx)
        current_difficulty = difficulties[course_idx]
        
        # Use the target course-grade distribution to calculate GPA utility.
        target_mean = avg_grades[course_idx] 
        target_std = sigma[course_idx]
        
        EU_gpa = 0
        for s_idx, s in enumerate(grade_levels):
            # Calculate the probability of attaining this grade level.
            p = self.calc_probability(s_idx, course_idx, target_mean)
            
            GPA_new = (self.prev_GPA * self.prev_credits + s * course_credit) / (self.prev_credits + course_credit)
            GPA_obs = delta * round(GPA_new / delta)
            
            is_loss = (GPA_obs - ref_point) < 0
            w = self.probability_weight(p, is_loss=is_loss)
            EU_gpa += w * self.prospect_value(GPA_obs - ref_point)
            
        # Calculate knowledge utility.
        if course_idx == 1:
            knowledge_gain = self.omega * (current_difficulty ** alpha_knowledge)
        else:
            knowledge_gain = self.omega * (current_difficulty ** alpha_knowledge)
            
        # Balance perceived GPA outcomes, knowledge gains, and effort.
        EU_total = gpa_weight * EU_gpa + knowledge_gain - self.theta * (current_difficulty ** 2)
        return EU_total

    def choose_course(self, delta_idx):
        return 1 if self.utility(delta_idx, 1) > self.utility(delta_idx, 0) else 0

    def calc_probability(self, s_idx, course_idx, raw_mu):
        """Calculate the probability of a specific grade level."""
        '''
        s = grade_levels[s_idx]
        s_high = np.inf if s_idx == 0 else grade_levels[s_idx - 1]
        
        course_std = sigma[course_idx]                
        lo = (s - raw_mu) / course_std
        hi = (s_high - raw_mu) / course_std
        
        prob = norm.cdf(hi) - norm.cdf(lo)
        return max(0, prob)
        '''
        s = grade_levels[s_idx]
        s_high = np.inf if s_idx == 0 else grade_levels[s_idx - 1]
        course_std = sigma[course_idx]
        course_mean = avg_grades[course_idx]
        pos_hi = norm.cdf((s_high - course_mean) / course_std)
        pos_lo = norm.cdf((s - course_mean) / course_std)
        if course_idx == 0:
            score_high = score_easy[int(pos_hi * (len(score_easy) - 1))] if pos_hi < 1 else score_easy[-1]
            score_low = score_easy[int(pos_lo * (len(score_easy) - 1))] if pos_lo < 1 else score_easy[-1]
        else:
            score_high = score_hard[int(pos_hi * (len(score_hard) - 1))] if pos_hi < 1 else score_hard[-1]
            score_low = score_hard[int(pos_lo * (len(score_hard) - 1))] if pos_lo < 1 else score_hard[-1]

        self_mean = self.ability - difficulties[course_idx]
        self_std = sigma[course_idx]

        if s_idx == 0:
            score_high = 1e9  # Use a large upper score bound for the highest grade level.

        prob = norm.cdf((score_high - self_mean) / self_std) - norm.cdf((score_low - self_mean) / self_std)

        # print(f"Student Ability: {self.ability}, Course {course_idx}, Grade {s}: Score Range [{score_low:.2f}, {score_high:.2f}], Probability: {prob:.4f}")

        return max(0, prob)
        

# ==================== Rank mapping ====================
def apply_rank_based_normal_distribution_floor(students, course_idx):
    """
    1. Generate raw scores from ability and course difficulty.
    2. Calculate each student's percentile rank.
    3. Map percentiles to the target normal grade distribution.
    4. Clip grades to [0, 4] and round down to an available grade level.
    """
    # Target course-grade distribution parameters.

    target_mean = avg_grades[course_idx]
    target_std = sigma[course_idx]

    # 1. Generate a raw score for each student.
    raw_scores = np.array([s.generate_raw_score(course_idx) for s in students])
    
    # 2. Calculate percentile ranks from raw scores.
    ranks = raw_scores.argsort().argsort()  # Rank scores in ascending order.
    percentiles = ranks / (len(students) - 1)
    
    # 3. Map percentile ranks to the target normal distribution.
    mapped_scores = norm.ppf(percentiles, loc=target_mean, scale=target_std)
    
    # 4. Clip grades to [0, 4].
    mapped_scores = np.clip(mapped_scores, 0.0, 4.0)
    
    # 5. Round down to the nearest available grade level.
    for i, s in enumerate(students):
        score = mapped_scores[i]
        # Find the highest grade level no greater than the score.
        eligible_levels = grade_levels[grade_levels <= score]
        s.final_score = eligible_levels.max() if len(eligible_levels) > 0 else 0.0

# ==================== Ability thresholds A* ====================
def compute_threshold(delta_idx):
    A_grid = np.linspace(3.0, 4.0, 100)
    A_star = []
    diffs = []
    for A in A_grid:
        s = Student(0, A, A, 27)
        diffs.append(s.utility(delta_idx, 1) - s.utility(delta_idx, 0))
    for i in range(len(diffs)-1):
        if diffs[i] * diffs[i+1] <= 0:
            A_star.append(round(A_grid[i], 3))
    return A_star if A_star else "No crossing"


    
def plot_comprehensive_transition_bar(abilities, students_list):
    """
    Plot the distribution of course-choice transitions.
    students_list[0] contains students before reform (delta = 0.01).
    students_list[1] contains students after reform (delta = 0.1).
    """
    # 1. Collect course-choice data.
    # delta_idx = 0 (before), delta_idx = 1 (after)
    decisions_before = [s.choose_course(0) for s in students_list[0]]
    decisions_after = [s.choose_course(1) for s in students_list[1]]
    
    # 2. Define ability bins.
    bins = np.linspace(3.0, 4.0, 11)  # Divide [3.0, 4.0] into 10 bins.
    bin_centers = (bins[:-1] + bins[1:]) / 2
    
    # 3. Initialize transition counters.
    results = {
        'Stable Hard': np.zeros(len(bin_centers)),
        'Easy to Hard': np.zeros(len(bin_centers)),
        'Hard to Easy': np.zeros(len(bin_centers)),
        'Stable Easy': np.zeros(len(bin_centers))
    }
    
    # 4. Count each transition category.
    for i in range(len(abilities)):
        a = abilities[i]
        b_idx = np.digitize(a, bins) - 1
        if b_idx >= len(bin_centers): b_idx = len(bin_centers) - 1
        
        before, after = decisions_before[i], decisions_after[i]
        
        if before == 1 and after == 1:
            results['Stable Hard'][b_idx] += 1
        elif before == 0 and after == 1:
            results['Easy to Hard'][b_idx] += 1
        elif before == 1 and after == 0:
            results['Hard to Easy'][b_idx] += 1
        else:
            results['Stable Easy'][b_idx] += 1

    # 5. Plot the results.
    plt.figure(figsize=(12, 7))
    bottom = np.zeros(len(bin_centers))
    
    colors = {
        'Stable Hard': '#4A90E2', # Dark blue.
        'Easy to Hard': '#50E3C2', # Emerald green.
        'Hard to Easy': '#FF6B6B', # Coral red.
        'Stable Easy': '#D3D3D3'  # Light gray.
    }
    
    for label, count_arr in results.items():
        plt.bar(bin_centers, count_arr, width=0.08, bottom=bottom, 
                label=label, color=colors[label], edgecolor='white', alpha=0.9)
        bottom += count_arr

    plt.axvline(x=np.mean(abilities), color='black', linestyle='--', alpha=0.5, label='Mean Ability')
    plt.title("Student Course Selection Transition (GPA Reform Impact)", fontsize=14)
    plt.xlabel("Student Ability (A)", fontsize=12)
    plt.ylabel("Number of Students", fontsize=12)
    plt.xticks(bins)
    plt.legend(loc='upper left', bbox_to_anchor=(1, 1))
    plt.grid(axis='y', linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.show()

# Call this function near the end of main().
# plot_comprehensive_transition_bar(abilities, students_list)



def analyze_and_plot_strategy_shift(students_list):
    """
    Analyze course-choice transitions and plot them against ability.
    """
    # Extract abilities and both choices for the same student cohort.
    abilities = [s.ability for s in students_list[0]]
    decisions_before = [s.choose_course(0) for s in students_list[0]]
    decisions_after = [s.choose_course(1) for s in students_list[1]]
    
    # Encode course-choice transition categories.
    # 0: Stable Easy, 1: Stable Hard, 2: Easy to Hard, 3: Hard to Easy
    shift_status = []
    for before, after in zip(decisions_before, decisions_after):
        if before == 0 and after == 0: shift_status.append(0)
        elif before == 1 and after == 1: shift_status.append(1)
        elif before == 0 and after == 1: shift_status.append(2)
        else: shift_status.append(3)
        
    shift_status = np.array(shift_status)
    abilities = np.array(abilities)
    
    # Plot the results.
    plt.figure(figsize=(10, 6))
    
    # Map transition categories to colors.
    colors = ['#D3D3D3', '#4A90E2', '#50E3C2', '#FF6B6B']
    labels = ['Stable Easy', 'Stable Hard', 'Easy to Hard', 'Hard to Easy']
    
    for i in range(4):
        mask = (shift_status == i)
        plt.scatter(abilities[mask], np.random.uniform(i-0.2, i+0.2, mask.sum()), 
                    c=colors[i], label=labels[i], alpha=0.6, s=15)
        
    plt.title("Course Selection Strategy Shift by Ability", fontsize=14)
    plt.xlabel("Student Ability (GPA)", fontsize=12)
    plt.ylabel("Strategy Transition Type", fontsize=12)
    plt.yticks(range(4), labels)
    plt.grid(axis='x', linestyle='--', alpha=0.5)
    plt.legend()
    plt.show()

    

def plot_detailed_strategy_transition_percentage(abilities, students_list):
    """
    Plot net transition percentages with explicit boundaries and spline roots.
    """
    decisions_before = [s.choose_course(0) for s in students_list[0]]
    decisions_after = [s.choose_course(1) for s in students_list[1]]
    
    # Use fine ability bins with an explicit upper bound of 4.0.
    bins = np.arange(3.0, 4.01, 0.01)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    
    counts = {'Easy to Hard': np.zeros(len(bin_centers)),
              'Hard to Easy': np.zeros(len(bin_centers)),
              'Total': np.zeros(len(bin_centers))}
    
    # Aggregate observations.
    for i in range(len(abilities)):
        # Keep ability values within [3.0, 4.0].
        a = np.clip(abilities[i], 3.0, 4.0)
        b_idx = np.digitize(a, bins) - 1
        
        # Handle the upper bin boundary.
        if b_idx < 0: b_idx = 0
        if b_idx >= len(bin_centers): b_idx = len(bin_centers) - 1
        
        counts['Total'][b_idx] += 1
        before, after = decisions_before[i], decisions_after[i]
        
        if before == 0 and after == 1: counts['Easy to Hard'][b_idx] += 1
        elif before == 1 and after == 0: counts['Hard to Easy'][b_idx] += 1

    # Net percentage = Hard-to-Easy share minus Easy-to-Hard share.
    safe_total = np.where(counts['Total'] == 0, 1, counts['Total'])
    net_transition = (counts['Hard to Easy'] - counts['Easy to Hard']) / safe_total * 100

    plt.figure(figsize=(14, 7))
    plt.plot(bin_centers, net_transition, label='Net Transition (Hard $\\rightarrow$ Easy - Easy $\\rightarrow$ Hard)', 
             color='#8e44ad', linewidth=2.5, marker='o', markersize=4)

    # Locate and annotate zero crossings.
    try:
        # Fit a cubic spline (k = 3), with smoothing controlled by s.
        spline = UnivariateSpline(bin_centers, net_transition, k=3, s=len(bin_centers)*0.5)
        der = spline.derivative()
        roots = der.roots()
        
        for root in roots:
            if 3.0 <= root <= 4.0:
                plt.axvline(x=root, color='#c0392b', linestyle='--', linewidth=1.5)
                plt.scatter([root], [spline(root)], color='#c0392b', s=60, zorder=5)
                plt.annotate(f'Turning Point: {root:.3f}', 
                             xy=(root, spline(root)), 
                             xytext=(root+0.02, spline(root)+2),
                             fontsize=11, fontweight='bold',
                             arrowprops=dict(facecolor='#c0392b', shrink=0.05, width=1, headwidth=6))
    except Exception as e:
        print(f"Could not find turning points: {e}")

    plt.title("Net Strategy Transition Percentage by Student Ability", fontsize=15)
    plt.xlabel("Student Ability (GPA)", fontsize=13)
    plt.ylabel("Net Percentage (%)", fontsize=13)
    
    # Set explicit axis limits and ticks.
    plt.xlim(3.0, 4.0)
    plt.xticks(np.arange(3.0, 4.01, 0.05)) 
    
    plt.axhline(y=0, color='black', linestyle='-', linewidth=1)
    plt.legend(fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()


def plot_expected_grade_distribution_separate(students_before, students_after):
    # Extract expected scores (mu = ability - k * difficulty + noise).
    # Use the hard course (difficulties[1]) to compare score distributions.
    d_hard = difficulties[1]
    
    mu_before = [np.clip(s.ability - k_1 * d_hard + s.epsilon_0, 0, 4.0) for s in students_before]
    mu_after = [np.clip(s.ability - k_1 * d_hard + s.epsilon_1, 0, 4.0) for s in students_after]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    
    axes[0].hist(mu_before, bins=40, color='salmon', alpha=0.7, density=True, edgecolor='white')
    axes[0].set_title("Expectation Distribution (Before Reform, δ=0.01)")
    axes[0].set_xlabel("Subjective Expected GPA (Capped at 4.0)")
    axes[0].set_ylabel("Density")
    axes[0].grid(axis='y', linestyle='--', alpha=0.5)
    
    axes[1].hist(mu_after, bins=40, color='skyblue', alpha=0.7, density=True, edgecolor='white')
    axes[1].set_title("Expectation Distribution (After Reform, δ=0.1)")
    axes[1].set_xlabel("Subjective Expected GPA (Capped at 4.0)")
    axes[1].grid(axis='y', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.show()
    
def plot_reference_point_distribution(students_before, students_after):
    """
    Compare psychological reference-point distributions before and after reform.
    """
    # 1. Collect reference points for all students.
    # delta_idx = 0 is before reform; delta_idx = 1 is after reform.
    rt_before = [s.get_reference_point(0) for s in students_before]
    rt_after = [s.get_reference_point(1) for s in students_after]
    
    # 2. Set the plotting range; reference points are typically between 2.5 and 4.0.
    bins = np.linspace(2.5, 4.0, 20)
    
    plt.figure(figsize=(10, 6))
    
    # 3. Overlay histograms using transparency.
    plt.hist(rt_before, bins=bins, color='salmon', alpha=0.6, 
             label='Before Reform ($\delta=0.01$)', edgecolor='white', density=False)
    plt.hist(rt_after, bins=bins, color='skyblue', alpha=0.6, 
             label='After Reform ($\delta=0.1$)', edgecolor='white', density=False)
    
    # 4. Format the figure.
    plt.title("Distribution of Psychological Reference Points ($R_t$)", fontsize=14)
    plt.xlabel("Psychological Reference Point (GPA Scale)", fontsize=12)
    plt.ylabel("Number of Students", fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.4)
    plt.legend(loc='upper left')
    
    # Annotate the shift in mean reference points.
    plt.axvline(np.mean(rt_before), color='red', linestyle='--', label='Mean (Before)')
    plt.axvline(np.mean(rt_after), color='blue', linestyle='--', label='Mean (After)')
    
    plt.tight_layout()
    plt.show()
    
def plot_rt_change_by_ability():

    
    

    # 1. Define the ability range.
    ability_range = np.linspace(3.0, 4.0, 100)
    
    # 2. Calculate reference points using the fitted equations.
    # Before reform: 0.4092 * A + 2.2557.
    rt_before = 0.4092 * ability_range + 2.2557
    # After reform: 0.3031 * A + 2.6564.
    rt_after = 0.3031 * ability_range + 2.6564
    
    # 3. Plot the results.
    plt.figure(figsize=(10, 6))
    plt.plot(ability_range, rt_before, label='Before Reform ($\delta=0.01$)', 
             color='salmon', linewidth=3, linestyle='--')
    plt.plot(ability_range, rt_after, label='After Reform ($\delta=0.1$)', 
             color='skyblue', linewidth=3)
    
    # 4. Calculate and annotate the intersection.
    # 0.4092A + 2.2557 = 0.3031A + 2.6564 => 0.1061A = 0.4007 => A ≈ 3.77
    critical_a = 0.4007 / 0.1061
    plt.axvline(x=critical_a, color='gray', linestyle=':', alpha=0.7)
    plt.scatter([critical_a], [0.3031 * critical_a + 2.6564], color='black', zorder=5)
    plt.annotate(f'Critical Point: A={critical_a:.2f}', 
                 xy=(critical_a, 3.8), xytext=(critical_a-0.4, 3.9),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=5))

    # 5. Shade areas where the reference point rises or falls.
    plt.fill_between(ability_range, rt_before, rt_after, where=(rt_after > rt_before), 
                     color='red', alpha=0.1, label='Expectation Pressure Increase')
    plt.fill_between(ability_range, rt_before, rt_after, where=(rt_after <= rt_before), 
                     color='green', alpha=0.1, label='Expectation Pressure Decrease')

    # 6. Format the figure.
    plt.title("Shift of Psychological Reference Point ($R_t$) by Student Ability", fontsize=14)
    plt.xlabel("Student Ability (A)", fontsize=12)
    plt.ylabel("Reference Point ($R_t$)", fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()
    
def plot_comprehensive_selection_heatmap(student_template):
    """
    Plot a course-choice heatmap.
    X-axis: easy-course mean grade (3.0-4.0).
    Y-axis: hard-course mean grade (3.0-4.0).
    Cell annotation: hard-course selection share [before / after reform].
    """
    # 1. Use a 10-by-10 grid, recreating students at each mean-grade combination.
    res = 10
    easy_means = np.linspace(3.0, 4.0, res)
    hard_means = np.linspace(3.0, 4.0, res)
    
    # Initialize result matrices.
    # matrix_before[hard_idx, easy_idx] stores the pre-reform hard-course share.
    matrix_before = np.zeros((res, res))
    matrix_after = np.zeros((res, res))
    
    # Number of simulated students per grid point.
    # This scan has its own sample size, separate from the main cohort.
    num_temp_students = 100
    
    print(f"Calculating a {res}x{res} grid; simulated students per point: {num_temp_students}...")
    
    # 2. Iterate over all course-mean combinations.
    for i, h_mean in enumerate(hard_means):
        for j, e_mean in enumerate(easy_means):
            
            # Recreate students for each pair of course means.
            # The current Student methods read course means from module-level state.
            # Each grid cell temporarily supplies its own mean-grade environment.
            
            # Preserve the existing Student class interface.
            # Supply the course means through the shared avg_grades variable,
            # then restore its original value after evaluating the student.
            
            # Simulate course choices at this grid point.
            # Evaluate utility under the current easy- and hard-course means.
            # Use the existing utility calculation for both reporting regimes.
            choices_b = []
            choices_a = []
            
            # Generate students for the current course-mean combination.
            for _ in range(num_temp_students):
                # Draw ability uniformly.
                ability = np.random.uniform(3.0, 4.0)
                # Instantiate the student.
                s = Student(0, ability, ability, 27)
                
                # Apply the current course means before calculating utility.
                # The existing utility(delta_idx, course_idx) interface is retained.
                # Temporarily update global means to use the existing Student implementation.
                global avg_grades
                original_grades = avg_grades.copy()
                avg_grades = [e_mean, h_mean] # Easy-course mean, hard-course mean.
                
                choices_b.append(1 if s.utility(0, 1) > s.utility(0, 0) else 0)
                choices_a.append(1 if s.utility(1, 1) > s.utility(1, 0) else 0)
                
                # Restore the original course means.
                avg_grades = original_grades
            
            matrix_before[i, j] = np.mean(choices_b)
            matrix_after[i, j] = np.mean(choices_a)
            
    print("Calculation complete. Generating the heatmap...")

    # 3. Combine before- and after-reform shares into each cell annotation.
    annot_matrix = np.empty((res, res), dtype=object)
    for i in range(res):
        for j in range(res):
            annot_matrix[i, j] = f"{matrix_before[i, j]:.1f}\n/\n{matrix_after[i, j]:.1f}"

    # 4. Color cells by the post-reform hard-course share.
    plt.figure(figsize=(12, 10))
    sns.heatmap(matrix_after, 
                annot=annot_matrix, # Use paired before/after annotations.
                fmt="", 
                cmap='RdYlBu_r', 
                xticklabels=np.round(easy_means, 2), 
                yticklabels=np.round(hard_means, 2),
                cbar_kws={'label': 'Selection Ratio (After)'})
    
    plt.title("Selection Ratio of Hard Course\n[Before Reform / After Reform]", fontsize=14)
    plt.xlabel("Easy Course Mean Grade", fontsize=12)
    plt.ylabel("Hard Course Mean Grade", fontsize=12)
    plt.tight_layout()
    plt.show()
    
    
def plot_detailed_strategy_transition_percentage(abilities, students_list):
    """
    Plot net course-choice transitions against ability.
    1. Show observed percentages in bins of width 0.01.
    2. Use dense interpolation to display a smooth trend.
    3. Annotate transition thresholds where the fitted curve crosses zero.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.interpolate import UnivariateSpline

    decisions_before = [s.choose_course(0) for s in students_list[0]]
    decisions_after = [s.choose_course(1) for s in students_list[1]]
    
    # 1. Define ability bins with width 0.01.
    bins = np.arange(3.0, 4.01, 0.01)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    
    counts = {'Easy to Hard': np.zeros(len(bin_centers)),
              'Hard to Easy': np.zeros(len(bin_centers)),
              'Total': np.zeros(len(bin_centers))}
    
    # Aggregate observations.
    for i in range(len(abilities)):
        a = np.clip(abilities[i], 3.0, 4.0)
        b_idx = np.digitize(a, bins) - 1
        if b_idx < 0: b_idx = 0
        if b_idx >= len(bin_centers): b_idx = len(bin_centers) - 1
        
        counts['Total'][b_idx] += 1
        before, after = decisions_before[i], decisions_after[i]
        
        if before == 0 and after == 1: 
            counts['Easy to Hard'][b_idx] += 1
        elif before == 1 and after == 0: 
            counts['Hard to Easy'][b_idx] += 1

    # Calculate net transition percentages.
    safe_total = np.where(counts['Total'] == 0, 1, counts['Total'])
    net_transition = (counts['Hard to Easy'] - counts['Easy to Hard']) / safe_total * 100

    # Generate a smooth trend curve.
    plt.figure(figsize=(14, 7))
    
    # A. Plot the observed percentages in 0.01-width bins.
    plt.scatter(bin_centers, net_transition, color='#8e44ad', s=12, alpha=0.3, label='Raw Data Points (0.01 bin)')

    # B. Create a dense x-axis grid with 1,000 points.
    x_smooth = np.linspace(bin_centers.min(), bin_centers.max(), 1000)
    
    try:
        # Larger spline smoothing s reduces local fluctuations.
        # Use moderate smoothing to inspect behavior near 3.85 and 3.95.
        spline = UnivariateSpline(bin_centers, net_transition, k=3, s=len(bin_centers)*0.8)
        y_smooth = spline(x_smooth)
        
        # Plot the continuous fitted trend.
        plt.plot(x_smooth, y_smooth, color='#8e44ad', linewidth=3, label='Smoothed Trend (Spline)')

        # C. Locate zero crossings.
        der = spline.derivative()
        roots = der.roots()
        
        for root in roots:
            if 3.0 <= root <= 4.0:
                # Annotate only sufficiently steep crossings to exclude minor fluctuations.
                y_val = spline(root)
                plt.axvline(x=root, color='#c0392b', linestyle=':', linewidth=1, alpha=0.7)
                plt.scatter([root], [y_val], color='#c0392b', s=50, zorder=5)
                plt.annotate(f'{root:.3f}', 
                             xy=(root, y_val), 
                             xytext=(root+0.01, y_val+1),
                             fontsize=10, fontweight='bold', color='#c0392b')
    except Exception as e:
        print(f"Spline optimization notice: {e}")
        # Fall back to a line plot if spline fitting fails.
        plt.plot(bin_centers, net_transition, color='#8e44ad', alpha=0.5)

    # Format the figure.
    plt.title("Net Strategy Transition: From 'Hard to Easy' (Positive) to 'Easy to Hard' (Negative)", fontsize=14)
    plt.xlabel("Student Ability (GPA)", fontsize=12)
    plt.ylabel("Net Change Percentage (%)", fontsize=12)
    
    # Mark possible threshold behavior near 3.85 and 3.95.
    plt.axvline(x=3.85, color='gray', linestyle='--', alpha=0.3)
    plt.axvline(x=3.95, color='gray', linestyle='--', alpha=0.3)
    
    plt.xlim(3.0, 4.0)
    plt.xticks(np.arange(3.0, 4.01, 0.05))
    plt.axhline(y=0, color='black', linestyle='-', linewidth=1.2)
    plt.legend(loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.show()
    
    
def plot_utility_components_analysis_separated(delta_idx=1):
    """
    Plot utility components for each course on a separate figure.
    Display GPA ticks at intervals of 0.01.
    """
    ability_range = np.linspace(3.0, 4.0, 1001) 
    
    # Initialize containers for utility components.
    data = {
        'Easy': {'gpa': [], 'knowledge': [], 'cost': [], 'total': []},
        'Hard': {'gpa': [], 'knowledge': [], 'cost': [], 'total': []}
    }

    print(f"Calculating utility components at high resolution (N = 1001)...")

    for a in ability_range:
        s = Student(0, a, a, 27)
        for c_idx, c_name in enumerate(['Easy', 'Hard']):
            # 1. GPA utility based on prospect theory.
            ref_point = s.get_reference_point(delta_idx)
            target_mean = avg_grades[c_idx]
            eu_gpa = 0
            for s_idx, grade_val in enumerate(grade_levels):
                p = s.calc_probability(s_idx, c_idx, target_mean)
                gpa_new = (s.prev_GPA * s.prev_credits + grade_val * course_credit) / (s.prev_credits + course_credit)
                # Apply the reporting precision delta.
                gpa_obs = delta_list[delta_idx] * round(gpa_new / delta_list[delta_idx])
                eu_gpa += s.probability_weight(p, (gpa_obs - ref_point) < 0) * s.prospect_value(gpa_obs - ref_point)
            
            # 2. Knowledge gains and effort costs.
            k_gain = s.omega * (difficulties[c_idx] ** alpha_knowledge)
            e_cost = s.theta * (difficulties[c_idx] ** 2)
            
            data[c_name]['gpa'].append(gpa_weight * eu_gpa)
            data[c_name]['knowledge'].append(k_gain)
            data[c_name]['cost'].append(-e_cost) 
            data[c_name]['total'].append(gpa_weight * eu_gpa + k_gain - e_cost)

    # ==================== Two separate utility figures ====================
    
    course_types = [('Easy', 'Easy Course (Easy-A)'), ('Hard', 'Hard Course (Challenge)')]
    colors = ['#FF6B6B', '#4ECDC4', '#FFD93D', '#2C3E50']

    for c_key, c_title in course_types:
        # Create a separate, large figure for each course.
        plt.figure(figsize=(16, 10)) 
        
        # Plot the main utility curves.
        plt.plot(ability_range, data[c_key]['gpa'], label='GPA Utility (Prospect Theory)', color=colors[0], lw=2.5)
        plt.plot(ability_range, data[c_key]['knowledge'], label='Knowledge Gain', color=colors[1], lw=2.5)
        plt.plot(ability_range, data[c_key]['cost'], label='Effort Cost (Negative)', color=colors[2], lw=2, ls='--')
        plt.plot(ability_range, data[c_key]['total'], label='TOTAL NET UTILITY', color=colors[3], lw=4)

        # Annotate ability values 3.85, 3.95, 3.97, and 3.98.
        critical_points = [3.85, 3.95, 3.98]
        for x_val in critical_points:
            idx = np.abs(ability_range - x_val).argmin()
            y_total = data[c_key]['total'][idx]
            
            # Draw vertical reference lines.
            plt.axvline(x=x_val, color='gray', linestyle='--', alpha=0.4)
            # Mark selected points.
            plt.scatter(x_val, y_total, color='black', s=100, zorder=5, edgecolors='white')
            # Add text annotations.
            plt.annotate(f'A={x_val}\nU={y_total:.3f}', 
                         (x_val, y_total), 
                         xytext=(15, 10), textcoords='offset points',
                         fontsize=12, fontweight='bold',
                         arrowprops=dict(arrowstyle="->", color='black'))

        # Set axis ticks to show intervals of 0.01.
        plt.title(f"Detailed Utility Decomposition: {c_title}\n(Step=0.01, Delta={delta_list[delta_idx]})", fontsize=18, pad=20)
        plt.xlabel("Student Original Ability (GPA)", fontsize=14)
        plt.ylabel("Utility Value", fontsize=14)
        
        # Use major ticks every 0.05 and minor ticks every 0.01.
        plt.xticks(np.arange(3.0, 4.01, 0.05))
        plt.gca().set_xticks(np.arange(3.0, 4.01, 0.01), minor=True)
        
        # Show the finer 0.01 grid with minor gridlines.
        plt.grid(True, which='major', linestyle='-', alpha=0.3)
        plt.grid(True, which='minor', linestyle=':', alpha=0.1)
        
        plt.axhline(0, color='black', lw=1.5)
        plt.legend(loc='best', fontsize=12, shadow=True)
        
        # Focus the x-axis on [3.0, 4.0].
        plt.xlim(3.0, 4.0)
        
        plt.show() # Display one figure after each course iteration.
        
        
def plot_gpa_utility_difference(delta_idx=1):
    """
    Plot hard-course GPA utility minus easy-course GPA utility.
    Inspect where the GPA-utility disadvantage starts to narrow at delta = 0.01.
    """
    ability_range = np.linspace(3.0, 4.0, 1001)
    gpa_diff = []

    print(f"Calculating GPA-utility differences at {len(ability_range)} ability points...")

    for a in ability_range:
        s = Student(0, a, a, 27)
        gpa_utilities = []
        
        for c_idx in [0, 1]: # 0: Easy, 1: Hard
            ref_point = s.get_reference_point(delta_idx)
            target_mean = avg_grades[c_idx]
            eu_gpa = 0
            for s_idx, grade_val in enumerate(grade_levels):
                p = s.calc_probability(s_idx, c_idx, target_mean)
                gpa_new = (s.prev_GPA * s.prev_credits + grade_val * course_credit) / (s.prev_credits + course_credit)
                # Apply the reporting precision delta.
                gpa_obs = delta_list[delta_idx] * round(gpa_new / delta_list[delta_idx])
                eu_gpa += s.probability_weight(p, (gpa_obs - ref_point) < 0) * s.prospect_value(gpa_obs - ref_point)
            
            gpa_utilities.append(gpa_weight * eu_gpa)
        
        # Difference = hard-course GPA utility minus easy-course GPA utility.
        gpa_diff.append(gpa_utilities[1] - gpa_utilities[0])

    # ==================== Plotting ====================
    plt.figure(figsize=(16, 8))
    plt.plot(ability_range, gpa_diff, color='#8E44AD', lw=3, label='Hard GPA Utility - Easy GPA Utility')
    
    # Shade positive and negative GPA-utility differences separately.
    plt.fill_between(ability_range, gpa_diff, 0, where=(np.array(gpa_diff) < 0), color='#E74C3C', alpha=0.2, label='GPA Loss (Hard vs Easy)')
    plt.fill_between(ability_range, gpa_diff, 0, where=(np.array(gpa_diff) >= 0), color='#2ECC71', alpha=0.2, label='GPA Gain (Hard vs Easy)')

    # Annotate selected threshold values.
    focus_points = [3.85, 3.95, 3.98]
    for x_val in focus_points:
        idx = np.abs(ability_range - x_val).argmin()
        y_val = gpa_diff[idx]
        plt.axvline(x=x_val, color='black', linestyle='--', alpha=0.3)
        plt.scatter(x_val, y_val, color='black', s=60, zorder=5)
        plt.annotate(f'Ability: {x_val}\nDiff: {y_val:.3f}', 
                     (x_val, y_val), xytext=(10, 15), textcoords='offset points',
                     arrowprops=dict(arrowstyle="->", color='black'), fontsize=11, fontweight='bold')

    plt.title(f"GPA Utility Premium (Hard - Easy) at $\delta={delta_list[delta_idx]}$", fontsize=16, fontweight='bold')
    plt.xlabel("Student Original Ability (GPA)", fontsize=13)
    plt.ylabel("Utility Difference", fontsize=13)
    
    # Add a finer grid.
    plt.xticks(np.arange(3.0, 4.01, 0.05))
    plt.gca().set_xticks(np.arange(3.0, 4.01, 0.01), minor=True)
    plt.grid(True, which='major', alpha=0.3)
    plt.grid(True, which='minor', alpha=0.1, linestyle=':')
    
    plt.axhline(0, color='black', lw=1.5)
    plt.legend(loc='lower right', frameon=True, shadow=True)
    plt.tight_layout()
    plt.show()
    
def plot_reference_delta_analysis():
    """
    Plot the reference point at delta = 0.1 minus that at delta = 0.01.
    Focus on ability values between 3.75 and 3.85.
    """
    # Use a dense sampling grid to reveal small changes.
    ability_range = np.linspace(3.7, 3.8, 501)
    
    ref_diff = []

    print("Analyzing reference-point differences over ability range 3.75-3.85...")

    for a in ability_range:
        s = Student(0, a, a, 27)
        # Difference = reference point at delta = 0.1 minus that at delta = 0.01.
        r_01 = s.get_reference_point(1)
        r_001 = s.get_reference_point(0)
        ref_diff.append(r_01 - r_001)

    # ==================== Plotting ====================
    plt.figure(figsize=(12, 7))
    
    # Plot the reference-point difference.
    plt.plot(ability_range, ref_diff, color='#8E44AD', lw=3, label='Expectation Premium ($Ref_{0.1} - Ref_{0.01}$)')
    
    # Shade the increase in the reference point.
    plt.fill_between(ability_range, ref_diff, 0, color='#8E44AD', alpha=0.1)

    # Annotate ability 3.80.
    mid_idx = np.abs(ability_range - 3.80).argmin()
    y_val = ref_diff[mid_idx]
    plt.scatter(3.80, y_val, color='black', s=80, zorder=5)
    plt.annotate(f'Ability: 3.80\nPremium: {y_val:.4f}', 
                 (3.80, y_val), xytext=(20, 20), textcoords='offset points',
                 arrowprops=dict(arrowstyle="->"), fontsize=11, fontweight='bold')

    # Format the figure.
    plt.title("Psychological Expectation Gap: $\delta=0.1$ vs $\delta=0.01$\n(Focus: 3.75-3.85)", fontsize=15, fontweight='bold')
    plt.xlabel("Student Original Ability", fontsize=12)
    plt.ylabel("Reference Point Difference", fontsize=12)
    
    # Use finer axis ticks.
    plt.xticks(np.arange(3.7, 3.8, 0.01))
    plt.gca().set_xticks(np.arange(3.7, 3.8, 0.002), minor=True)
    
    plt.grid(True, which='both', linestyle='--', alpha=0.3)
    plt.axhline(0, color='black', lw=1.2)
    plt.legend(loc='upper right', frameon=True, shadow=True)
    
    plt.xlim(3.7, 3.8)
    plt.tight_layout()
    plt.show()
    
def plot_utility_heatmap():
    """
    Plot psychological surplus against student ability and course mean grade.
    Identify where reported GPA exceeds the psychological reference point most.
    """
    # 1. Define the sampling grids.
    ability_samples = np.linspace(3.7, 4.0, 31)   # Student ability.
    target_mean_samples = np.linspace(3.4, 4.0, 31) # Course mean grade, used as a proxy for difficulty.
    
    # 2. Initialize the surplus matrix.
    surplus_matrix = np.zeros((len(ability_samples), len(target_mean_samples)))

    print("Generating heatmap data across the decision space...")

    for i, a in enumerate(ability_samples):
        s = Student(0, a, a, 27)
        ref_01 = s.get_reference_point(1) # Get the psychological reference point at delta = 0.1.
        
        for j, t_mean in enumerate(target_mean_samples):
            # Calculate the expected updated GPA for this course.
            gpa_new = (s.prev_GPA * s.prev_credits + t_mean * course_credit) / (s.prev_credits + course_credit)
            obs_01 = 0.1 * round(gpa_new / 0.1)
            
            # Store psychological surplus (observed GPA minus reference point).
            surplus_matrix[i, j] = obs_01 - ref_01

    # 3. Plot the results.
    plt.figure(figsize=(14, 10))
    # Use RdBu_r: red indicates surplus; blue indicates shortfall.
    ax = sns.heatmap(surplus_matrix, 
                     xticklabels=np.round(target_mean_samples, 2), 
                     yticklabels=np.round(ability_samples, 2),
                     cmap="RdBu_r", center=0,
                     cbar_kws={'label': 'Psychological Surplus ($Obs_{0.1} - Ref_{0.1}$)'})

    plt.title("Strategic Selection Heatmap: When do you feel 'Rewarded'?", fontsize=16, fontweight='bold')
    plt.xlabel("Course Average Grade (Ease of Course)", fontsize=12)
    plt.ylabel("Student Original Ability", fontsize=12)
    
    # Reduce axis-label density for readability.
    for i, label in enumerate(ax.get_xticklabels()):
        if i % 2 != 0: label.set_visible(False)
    for i, label in enumerate(ax.get_yticklabels()):
        if i % 2 != 0: label.set_visible(False)

    plt.tight_layout()
    plt.show()
    
def plot_net_percentage_comprehensive():
    """
    Plot net percentage (NP) against GPA.
    NP = P(hard-course utility > easy-course utility)
         - P(easy-course utility > hard-course utility).
    Thin curves show course-mean combinations; the main curve shows their mean.
    """
    ability_range = np.linspace(3.5, 4.0, 101)
    
    # Define sampling ranges for easy- and hard-course mean grades.
    easy_means = [3.8, 3.9]        # Sample easy-course means.
    hard_means = [3.4, 3.5, 3.6]   # Sample hard-course means.
    
    all_np_results = []

    plt.figure(figsize=(14, 8))

    # 1. Iterate over all course-mean combinations.
    for e_m in easy_means:
        for h_m in hard_means:
            current_np = []
            for a in ability_range:
                s = Student(0, a, a, 27)
                
                # Calculate course utility from GPA utility, knowledge gains, and effort costs.
                def get_total_utility(c_idx, target_mean):
                    # GPA utility based on prospect theory.
                    ref_point = s.get_reference_point(1) # delta=0.1
                    eu_gpa = 0
                    for s_idx, grade_val in enumerate(grade_levels):
                        p = s.calc_probability(s_idx, c_idx, target_mean)
                        gpa_new = (s.prev_GPA * s.prev_credits + grade_val * course_credit) / (s.prev_credits + course_credit)
                        gpa_obs = 0.1 * round(gpa_new / 0.1)
                        eu_gpa += s.probability_weight(p, (gpa_obs - ref_point) < 0) * s.prospect_value(gpa_obs - ref_point)
                    
                    # Knowledge gains and effort costs.
                    k_gain = s.omega * (difficulties[c_idx] ** alpha_knowledge)
                    e_cost = s.theta * (difficulties[c_idx] ** 2)
                    return gpa_weight * eu_gpa + k_gain - e_cost

                u_easy = get_total_utility(0, e_m)
                u_hard = get_total_utility(1, h_m)
                
                # Calculate net percentage.
                # In this deterministic comparison, the signed decision is 1, 0, or -1.
                # With random perturbations, an average would represent a probability difference.
                np_val = 100 if u_hard > u_easy else -100
                current_np.append(np_val)
            
            all_np_results.append(current_np)
            # Plot each course-mean combination as a thin background curve.
            plt.plot(ability_range, current_np, color='gray', alpha=0.2, lw=1)

    # 2. Calculate and plot the mean curve.
    mean_np = np.mean(all_np_results, axis=0)
    plt.plot(ability_range, mean_np, color='#E74C3C', lw=4, label='Mean Net Percentage')

    # 3. Format the figure.
    plt.axhline(0, color='black', lw=1.5, linestyle='--')
    plt.title("Net Percentage Analysis: Propensity to Choose Hard vs. Easy Course", fontsize=16)
    plt.xlabel("Student Original GPA", fontsize=12)
    plt.ylabel("Net Percentage (%) \n (Positive: Pro-Hard | Negative: Pro-Easy)", fontsize=12)
    
    # Mark ability values 3.85 and 3.95.
    for x_p in [3.85, 3.95]:
        plt.axvline(x=x_p, color='blue', alpha=0.3, linestyle=':')
        idx = np.abs(ability_range - x_p).argmin()
        plt.scatter(x_p, mean_np[idx], color='blue', s=80, zorder=5)

    plt.grid(True, which='both', alpha=0.3)
    plt.legend()
    plt.show()
    
def plot_np_strategic_heatmap(gap=0.2, delta_idx=1):
    """
    Plot a decision heatmap.
    X-axis: hard-course mean grade (3.2-3.8).
    Y-axis: student ability (3.7-4.0).
    Color: NP, the signed hard-course preference percentage.
    Annotation: d(NP)/d(GPA), estimated decision sensitivity.
    """
    # 1. Configure sampling grids.
    res_a = 12  # Y-axis ability resolution.
    res_h = 10  # X-axis course-mean resolution.
    ability_range = np.linspace(3.7, 4.0, res_a)
    hard_mean_range = np.linspace(3.2, 3.8, res_h)
    
    np_matrix = np.zeros((res_a, res_h))
    slope_matrix = np.zeros((res_a, res_h))
    
    print(f"Calculating the decision heatmap and slope matrix for gap = {gap}...")

    # 2. Run the main calculation loop.
    for j, h_m in enumerate(hard_mean_range):
        e_m = h_m + gap
        
        # Define a local helper to calculate NP at one point.
        def get_point_np(a_val):
            # Temporarily update global course means for the existing Student implementation.
            global avg_grades
            old_grades = avg_grades
            avg_grades = [e_m, h_m]  # Easy-course mean, hard-course mean.
            
            s_temp = Student(0, a_val, a_val, 27)
            u_h = s_temp.utility(delta_idx, 1)
            u_e = s_temp.utility(delta_idx, 0)
            
            avg_grades = old_grades # Restore the original course means.
            # NP is 100 for a hard-course choice and -100 for an easy-course choice.
            return 100 if u_h > u_e else -100

        for i, a in enumerate(ability_range):
            # Calculate NP at the current grid point.
            current_np = get_point_np(a)
            np_matrix[i, j] = current_np
            
            # Estimate d(NP)/d(GPA) using a centered finite difference.
            eps = 0.005 
            np_plus = get_point_np(a + eps)
            np_minus = get_point_np(a - eps)
            slope = (np_plus - np_minus) / (2 * eps)
            slope_matrix[i, j] = slope

    # 3. Plot the results.
    plt.figure(figsize=(16, 10))
    
    # Use RdBu_r to display signed course preferences.
    # Set vmin/vmax to -100/100 so that zero is the neutral midpoint.
    ax = sns.heatmap(np_matrix, 
                     xticklabels=np.round(hard_mean_range, 2), 
                     yticklabels=np.round(ability_range, 2),
                     annot=slope_matrix, fmt=".0f", 
                     cmap="RdBu", center=0, vmin=-100, vmax=100,
                     cbar_kws={'label': 'Net Percentage (NP) Value\n(Hard > Easy : Blue | Easy > Hard : Red)'})

    # 4. Format the figure.
    plt.title(f"Strategic Selection Analysis (Difficulty Gap = {gap}, $\delta$ = {delta_list[delta_idx]})\nText Annotations: d(NP)/d(GPA) Slope", 
              fontsize=16, fontweight='bold', pad=20)
    plt.xlabel("Absolute Hard Course Mean Grade (Difficulty)", fontsize=13)
    plt.ylabel("Student Ability (GPA)", fontsize=13)
    
    # Invert the y-axis so that 4.0 appears at the top.
    plt.gca().invert_yaxis()
    
    # Add reference lines at ability values 3.85 and 3.95.
    for critical_a in [3.85, 3.95]:
        # Locate the nearest grid indices.
        idx = np.abs(ability_range - critical_a).argmin()
        plt.axhline(y=idx + 0.5, color='yellow', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.show()
    
def plot_real_rt_with_noise():
    # 1. Sample abilities in [3.0, 4.0] at intervals of 0.05.
    ability_sample = np.arange(3.0, 4.01, 0.01)
    
    rt_diff_real = []
    
    # 2. Sample students and calculate reference-point differences.
    for a in ability_sample:
        # Instantiate each student to include reference-point noise.
        s = Student(sid=0, ability=a, prev_GPA=a, prev_credits=27)
        diff = s.get_reference_point(delta_idx=1) - s.get_reference_point(delta_idx=0)
        rt_diff_real.append(diff)

    # 3. Plot the results.
    plt.figure(figsize=(14, 7))
    
    # Plot noisy differences at ability intervals of 0.05.
    plt.plot(ability_sample, rt_diff_real, color='#8E44AD', marker='o', 
             markersize=5, label='Actual $R_t$ Shift (Step=0.05)', linewidth=2)

    # Draw the zero baseline.
    plt.axhline(y=0, color='black', linewidth=1.5, alpha=0.7)
    
    # The fitted reference-point equations cross near A = 3.77.
    plt.axvline(x=3.776, color='#E67E22', linestyle='--', alpha=0.8, 
                label='Theoretical Intersection (A≈3.78)')

    # Shade positive and negative reference-point changes.
    plt.fill_between(ability_sample, rt_diff_real, 0, where=(np.array(rt_diff_real) > 0), 
                     color='#E74C3C', alpha=0.1, label='Pressure Increased (Lower GPA)')
    plt.fill_between(ability_sample, rt_diff_real, 0, where=(np.array(rt_diff_real) <= 0), 
                     color='#2ECC71', alpha=0.1, label='Pressure Released (Higher GPA)')

    # Annotate ability 3.85.
    idx_385 = np.abs(ability_sample - 3.85).argmin()
    plt.annotate('Focus: 3.85', xy=(3.85, rt_diff_real[idx_385]), xytext=(3.88, rt_diff_real[idx_385]-0.05),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1))

    plt.title("Net Shift in Psychological Reference Point ($R_t$ After - Before)", fontsize=14)
    plt.xlabel("Student Ability (GPA Scale)", fontsize=12)
    plt.ylabel("Difference in $R_t$ (Positive = Higher Stress)", fontsize=12)
    
    plt.xticks(np.arange(3.0, 4.1, 0.1))
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.show()

plot_real_rt_with_noise()

# ==================== Main program ====================
def main():
    # 1. Initialize the ability distribution.
    from scipy.stats import truncnorm
    mean_ability = 3.710
    std_ability = 0.236
    lower, upper = 3.0, 4.0
    a, b = (lower - mean_ability) / std_ability, (upper - mean_ability) / std_ability
    abilities = truncnorm(a, b, loc=mean_ability, scale=std_ability).rvs(student_size)
    abilities = np.clip(abilities, 3.0, 4.0)

    # Retain both student cohorts for subsequent comparisons.
    students_list = []
    
    # 2. Simulate and evaluate both reporting regimes.
    # Both reporting regimes use the same sampled ability values.
    for delta_idx, label in enumerate(["Before reform delta=0.01", "After reform delta=0.1"]):
        # Create a full student cohort for the current reporting regime.
        students = [Student(i, abilities[i], abilities[i], np.random.randint(23, 29)) for i in range(student_size)]
        students_list.append(students) # Retain the cohort for plotting.

        global score_hard, score_easy

        for i, s in enumerate(students):
            score_hard[i] = s.ability - difficulties[1]
            score_easy[i] = s.ability - difficulties[0]

        score_easy.sort()
        score_hard.sort()

        # print(score_easy, score_hard)
        
        # Students choose courses under the current reporting regime.
        choices = [s.choose_course(delta_idx) for s in students]

        # Simulate course scores.
        grades = [s.simulate_grade_discrete(c) for s, c in zip(students, choices)]
        grades_hard = [g for g, c in zip(grades, choices) if c == 1]
        grades_easy = [g for g, c in zip(grades, choices) if c == 0]

        # Print summary statistics.
        print(f"\n--- {label} ---")
        print(f"Hard-course selection share: {len(grades_hard)/student_size:.2%}")
        print(f"Easy-course selection share: {len(grades_easy)/student_size:.2%}")
        print(f"Detected ability thresholds A*: {compute_threshold(delta_idx)}")

        # Plot ability distributions by course choice.
        plt.figure(figsize=(8,5))
        plt.hist(abilities, bins=25, alpha=0.3, label="Total Students", color="grey")
        plt.hist([s.ability for s, c in zip(students, choices) if c == 1], bins=25, alpha=0.6, label="Choose Hard", color="royalblue")
        plt.title(f"Ability distribution of choices ({label})")
        plt.legend()
        plt.show()

        # Plot course-grade distributions.
        def get_counts(grades):
            unique, counts = np.unique(grades, return_counts=True)
            d = dict(zip(unique, counts))
            return [d.get(level, 0) for level in grade_levels]

        counts_hard = get_counts(grades_hard)
        counts_easy = get_counts(grades_easy)
        
        x = np.arange(len(grade_levels))
        width = 0.35
        plt.figure(figsize=(10, 6))
        plt.bar(x - width/2, counts_hard, width, label="Hard Course", color="royalblue", alpha=0.7)
        plt.bar(x + width/2, counts_easy, width, label="Easy Course", color="orange", alpha=0.7)
        plt.xticks(x, grade_levels)
        plt.title(f"GPA distribution ({label})")
        plt.xlabel("GPA Grade Levels")
        plt.ylabel("Number of Students")
        plt.legend()
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        plt.show()

    # 3. Generate comparison figures.
    print("\nGenerating comparative figures...")

    # Compare expected score distributions in separate figures.
    plot_expected_grade_distribution_separate(students_list[0], students_list[1])
    plot_comprehensive_transition_bar(abilities, students_list)
    plot_reference_point_distribution(students_list[0], students_list[1])
    # Compare reference points across ability levels.
    plot_rt_change_by_ability()
    plot_detailed_strategy_transition_percentage(abilities, students_list)
    analyze_and_plot_strategy_shift(students_list)
    plot_comprehensive_selection_heatmap(None)
    plot_utility_components_analysis_separated(delta_idx=1)
    plot_gpa_utility_difference(delta_idx=1)
    plot_reference_delta_analysis()
    plot_utility_heatmap()
    plot_net_percentage_comprehensive()
    plot_np_strategic_heatmap(gap=0.2, delta_idx=1)
    plot_real_rt_with_noise()
    
if __name__ == "__main__":
    main()
