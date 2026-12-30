#pragma once

#include <map>
#include <vector>
#include <string>
#include <random>

#include <Eigen/Dense>

#ifndef M_PI
    #define M_PI 3.14159265358979323846
#endif

/**
 * @brief Configuration class for Hopf oscillator models
 * Contains all parameters needed for both simulation and optimization
 */
class HopfConfig 
{
public:
    HopfConfig() = default;

    // Enum for noise type
    enum class Noise {
        NOISE_NONE = 0,
        NOISE_NORMAL = 1,
        NOISE_UNIFORM = 2,
        NOISE_ERROR = -1
    };

    // === CORE MODEL PARAMETERS ===
    Eigen::MatrixXd gec_matrix{};               // N×N GEC matrix (effective connectivity)
    Eigen::MatrixXd structural_sc{};            // N×N structural connectivity 
    Eigen::VectorXd regional_frequencies{};     // N×1 frequency vector (Hz)
    int N{0};                                   // Number of brain regions
    
    // Simulation parameters
    int T{0};                                   // Number of BOLD timepoints to simulate
    double TR{0.72};                            // Repetition time (sampling rate in seconds)
    double dt{0.0};                             // Integration time step (auto: 0.1*TR/2)
    double sigma{0.01};                         // Noise amplitude (default: 0.01)
    double a{-0.02};                            // Damping parameter (default: -0.02)
    int burnin_steps{3000};                     // Burn-in period (default: 3000 time units)
    Noise noise{Noise::NOISE_NORMAL};           // Noise type

    // === OPTIMIZATION PARAMETERS ===
    double learning_rate_FC{0.0002};            // Learning rate for FC error
    double learning_rate_FC_tau{0.00004};       // Learning rate for lag-FC error  
    double max_C{0.1};                          // Maximum GEC value
    int max_iterations{5000};                   // Maximum optimization iterations
    double convergence_threshold{0.001};        // Convergence threshold
    int tau{1};                                 // Time lag for lag-FC
    bool cooperative_only{true};                // Cooperative-only constraint
    unsigned int seed = 42;
    bool matlab_compatible_burnin{false};       // Burn-in strategy:
                                                // true: burn-in every iteration (MATLAB exact)
                                                // false: burn-in once only (performance mode)
    double alphaL1{0.0};                        // L1 regularization strength (default: 0.0, no regularization)
    int max_patience{0};                        // Early stopping patience: 
                                                // 0 = MATLAB aggressive (stop on ANY error increase)
                                                // 1+ = patience mode (stop after N checks without improvement)
        
    // === COMPUTED PARAMETERS (auto-filled) ===
    Eigen::MatrixXd omega_matrix{};             // Frequency matrix [N×2]
    Eigen::VectorXd sum_C{};                    // Row sums of GEC [N×1]
    double dsig{0.0};                           // Scaled noise amplitude

    /**
     * @brief Initialize computed parameters from core parameters
     */
    void initialize_computed_parameters() {
        if (dt <= 0) {
            dt = 0.1 * TR / 2.0;
        }
        dsig = std::sqrt(dt) * sigma;
        
        // Omega matrix: col 0 = -ω, col 1 = +ω
        omega_matrix.resize(N, 2);
        omega_matrix.col(0) = -2.0 * M_PI * regional_frequencies;
        omega_matrix.col(1) = 2.0 * M_PI * regional_frequencies;
        
        // Sum of connectivity (updated when GEC changes)
        update_sum_C();
    }

    /**
     * @brief Update sum_C when GEC matrix changes (for optimization)
     */
    void update_sum_C() {
        sum_C = gec_matrix.rowwise().sum();
    }

    /**
     * @brief Validate configuration parameters for simulation
     */
    bool is_valid_for_simulation() const {
        if (N <= 0) return false;
        if (gec_matrix.rows() != N || gec_matrix.cols() != N) return false;
        if (regional_frequencies.size() != N) return false;
        if (T <= 0 || TR <= 0) return false;
        if (sigma < 0) return false;
        return true;
    }

    /**
     * @brief Validate configuration parameters for optimization
     */
    bool is_valid_for_optimization() const {
        if (!is_valid_for_simulation()) return false;
        if (structural_sc.rows() != N || structural_sc.cols() != N) return false;
        return true;
    }

    /**
     * @brief Set up for optimization (initialize GEC from SC)
     */
    void setup_for_optimization() {
        // Initialize GEC from structural connectivity
        gec_matrix = 0.2 * structural_sc / structural_sc.maxCoeff();
        initialize_computed_parameters();
    }
    
    /**
     * @brief Set up for simulation (GEC already provided)
     */
    void setup_for_simulation() {
        initialize_computed_parameters();
    }
    
    /**
     * @brief Apply constraints during optimization
     */
    void apply_optimization_constraints() {
        // Cooperative-only constraint
        if (cooperative_only) {
            gec_matrix = gec_matrix.cwiseMax(0.0);
        }
        
        // Normalize to max_C
        double max_val = gec_matrix.maxCoeff();
        if (max_val > 0) {
            gec_matrix = (gec_matrix / max_val) * max_C;
        }
        
        // Update sum_C after changes
        update_sum_C();
    }
};