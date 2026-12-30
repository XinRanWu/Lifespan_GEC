#pragma once

#include "hopf_config.hpp"
#include <Eigen/Dense>
#include <random>
#include <iostream>
#include <cmath>

/**
 * @brief Hopf oscillator simulation class
 * Implements the Hopf oscillator model for simulating BOLD signals
 */
class HopfSimulator {
private:
    HopfConfig config;                          // Configuration object containing all parameters

    // Pre-allocated matrices for performance
    Eigen::MatrixXd z_state;                    // Current state [N×2]
    Eigen::MatrixXd output_bold;                // Output buffer [T×N]
    Eigen::MatrixXd suma_work;                  // Working matrix for connectivity sum
    Eigen::MatrixXd zz_work;                    // Working matrix for flipped z
    Eigen::MatrixXd noise_work;                 // Working matrix for noise
    Eigen::MatrixXd dz_dt_work;                 // Working matrix for derivatives
    Eigen::VectorXd amplitude_sq_work;          // Working vector for amplitude squared
    Eigen::MatrixXd a_matrix;                   // Damping matrix [N×2]
    Eigen::MatrixXd sum_C_matrix;               // Sum connectivity matrix [N×2]

    // Random number generation
    std::default_random_engine generator;
    std::normal_distribution<double> normal_dist;

    /**
     * @brief Pre-allocate all working memory
     */
    void preallocate_memory() {
        int N = config.N;
        int T = config.T;
        
        z_state.resize(N, 2);
        output_bold.resize(T, N);
        suma_work.resize(N, 2);
        zz_work.resize(N, 2);
        noise_work.resize(N, 2);
        dz_dt_work.resize(N, 2);
        amplitude_sq_work.resize(N);
        a_matrix.resize(N, 2);
        sum_C_matrix.resize(N, 2);
    }

    /**
     * @brief Setup constant matrices
     */
    void setup_matrices() {
        a_matrix.setConstant(config.a);
        sum_C_matrix = config.sum_C.replicate(1, 2);
    }

    /**
     * @brief Initialize oscillator state
     */
    void initialize_state() {
        z_state.setConstant(0.1);               // MATLAB: z = 0.1*ones(N,2)
    }

    /**
     * @brief Run burn-in period
     */
    void run_burnin() {
        initialize_state();

        double t = 0.0;
        while (t <= config.burnin_steps) {
            integration_step();
            t += config.dt;
        }
    }

    /**
     * @brief Single integration step (fully vectorized)
     */
    void integration_step() {
        // MATLAB: suma = GEC*z - sumC.*z
        suma_work.noalias() = config.gec_matrix * z_state;
        suma_work -= sum_C_matrix.cwiseProduct(z_state);
        
        // MATLAB: zz = z(:,end:-1:1) (flip columns)
        zz_work.col(0) = z_state.col(1);  // y -> first col
        zz_work.col(1) = z_state.col(0);  // x -> second col
        
        // MATLAB: z.*z+zz.*zz is actually x²+y² (amplitude squared)
        amplitude_sq_work.noalias() = z_state.col(0).cwiseProduct(z_state.col(0)) +
                                      z_state.col(1).cwiseProduct(z_state.col(1));
        
        // MATLAB: dt*(a.*z + zz.*omega - z.*(z.*z+zz.*zz) + suma)
        dz_dt_work.noalias() = a_matrix.cwiseProduct(z_state) +                     // a.*z
                               zz_work.cwiseProduct(config.omega_matrix) +          // zz.*omega
                               suma_work;                                           // + suma
        
        // Subtract nonlinear term: z.*(amplitude_sq) for each column
        dz_dt_work.col(0) -= z_state.col(0).cwiseProduct(amplitude_sq_work);       // x component
        dz_dt_work.col(1) -= z_state.col(1).cwiseProduct(amplitude_sq_work);       // y component
        
        // Generate noise: dsig*randn(N,2)
        generate_noise();
        
        // MATLAB: z = z + dt*(...) + dsig*randn(N,2)
        z_state.noalias() += config.dt * dz_dt_work + noise_work;
        
        // Numerical stability check
        check_numerical_stability();
    }

    /**
     * @brief Generate vectorized noise
     */
    void generate_noise() {
        if (config.noise == HopfConfig::Noise::NOISE_NORMAL) {
            for (int i = 0; i < config.N; ++i) {
                noise_work(i, 0) = config.dsig * normal_dist(generator);
                noise_work(i, 1) = config.dsig * normal_dist(generator);
            }
        } else {
            noise_work.setZero();
        }
    }
    
    /**
     * @brief Check and fix numerical instabilities
     */
    void check_numerical_stability() {
        for (int i = 0; i < config.N; ++i) {
            if (!std::isfinite(z_state(i, 0))) z_state(i, 0) = 0.1;
            if (!std::isfinite(z_state(i, 1))) z_state(i, 1) = 0.1;
        }
    }

public:
    /** 
     * @brief Constructor
     * @param sim_config Configuration object containing model parameters
     */
    explicit HopfSimulator(HopfConfig sim_config) 
        : config(std::move(sim_config)), generator(this->config.seed), normal_dist(0.0, 1.0) {

        // Setup before validation to ensure computed parameters are initialized
        this->config.setup_for_simulation();
        
        // Validate the fully configured object
        if (!this->config.is_valid_for_simulation()) {
            throw std::runtime_error("Invalid HopfConfig provided to HopfSimulator");
        }
        
        preallocate_memory();
        setup_matrices();
    }

    /**
     * @brief Run only burn-in without simulation (for performance mode initialization)
     */
    void burn_in_only() {
        run_burnin();           // Just do burn-in, save the state, don't simulate
    }

    /**
     * @brief Main simulation method - always does burn-in for MATLAB compatibility
     * @return BOLD timeseries [N×T]
     */
    Eigen::MatrixXd simulate() {
        run_burnin();
        return simulate_from_current_state();
    }
    
    /**
     * @brief Run simulation from current state (no burn-in) - performance mode
     * @return BOLD timeseries [N×T]
     */
    Eigen::MatrixXd simulate_from_current_state() {
        // Reset output buffer
        output_bold.setZero();
        
        int nn = 0;
        double t = 0.0;
        const double total_sim_time = (config.T - 1) * config.TR;
        
        while (t <= total_sim_time && nn < config.T) {
            integration_step();
            
            // Sampling condition
            double remainder = std::fmod(t, config.TR);
            if (remainder < config.dt / 2.0 || remainder > (config.TR - config.dt / 2.0)) {
                if (nn < config.T) {
                    output_bold.row(nn) = z_state.col(0).transpose();  // x-component
                    nn++;
                }
            }
            
            t += config.dt;
        }
        
        // Return N×T matrix (transpose from T×N internal storage)
        return output_bold.transpose();
    }

    /**
     * @brief Update GEC matrix (for optimization)
     * @param new_gec New GEC matrix
     */
    void update_GEC(const Eigen::MatrixXd& new_gec) {
        config.gec_matrix = new_gec;
        config.update_sum_C();
        sum_C_matrix = config.sum_C.replicate(1, 2);
    }
};