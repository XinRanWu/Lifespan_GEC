#pragma once

#include <memory>
#include <vector>
#include <chrono>
#include <iostream>
#include <Eigen/Dense>

#include "hopf_config.hpp"
#include "hopf_simulation.hpp"

/**
 * @brief Result structure for optimization
 */
struct OptimizationResult {
    Eigen::MatrixXd final_GEC;
    double final_FC_correlation;
    Eigen::MatrixXd final_FC_sim;
    Eigen::MatrixXd final_simulated_BOLD; // 最终计算 final_FC_sim 时使用的 BOLD 序列
    int iterations_completed;
    bool converged;
    std::vector<double> error_history;
    double runtime_seconds;
};

/**
 * @brief Hopf model optimizer, uses MATLAB as reference implementation
 */
class HopfOptimizer {
private:
    HopfConfig config;
    
    // Input data
    Eigen::MatrixXd empirical_TS;               // N×T empirical BOLD
    
    // Empirical targets (computed once and cached)
    Eigen::MatrixXd FC_emp;                     // Empirical FC
    Eigen::MatrixXd COV_emp;                    // Empirical covariance
    Eigen::MatrixXd FC_lag_emp;                 // Empirical lag-FC
    
    // Pre-allocated working matrices (avoid allocations in optimization loop)
    Eigen::MatrixXd FC_sim_buffer;
    Eigen::MatrixXd COV_sim_buffer;
    Eigen::MatrixXd FC_lag_sim_buffer;
    Eigen::MatrixXd sim_TS_buffer;
    Eigen::MatrixXd sim_centered_buffer;
    Eigen::MatrixXd transpose_buffer;
    
    // Simulator instance
    std::unique_ptr<HopfSimulator> simulator;

public:
    /**
     * @brief Constructor with improved initialization
     */
    HopfOptimizer(
        const Eigen::MatrixXd& empirical_timeseries,
        const Eigen::MatrixXd& structural_connectivity,
        const Eigen::VectorXd& regional_frequencies,
        double TR,
        const HopfConfig& optimization_config = HopfConfig{}
    ) : empirical_TS(empirical_timeseries) {
        
        // Setup configuration
        config = optimization_config;
        config.N = empirical_TS.rows();
        config.T = empirical_TS.cols();
        config.TR = TR;
        config.structural_sc = structural_connectivity;
        config.regional_frequencies = regional_frequencies;
        
        config.setup_for_optimization();

        if (!config.is_valid_for_optimization()) {
            throw std::runtime_error("Invalid configuration for HopfOptimizer");
        }
        
        std::cout << "HopfOptimizer initialized:" << std::endl;
        std::cout << "  N=" << config.N << " regions, T=" << config.T << " timepoints" << std::endl;
        std::cout << "  TR=" << TR << "s, Cooperative only=" << (config.cooperative_only ? "Yes" : "No") << std::endl;
        
        preallocate_memory();
        compute_empirical_targets();
        
        simulator = std::make_unique<HopfSimulator>(config);
    }

    /**
     * @brief Perform final evaluation with fresh burn-in simulation
     * Made to ensure the final FC correlation represents the intrinsic behavior
     * of the optimized GEC matrix, regardless of optimization strategy used
     */
    void perform_final_evaluation() {
        std::cout << "🎯 Final evaluation: Fresh burn-in simulation for optimized GEC..." << std::endl;
        
        // Always do fresh burn-in simulation for final evaluation
        simulator->update_GEC(config.gec_matrix);
        sim_TS_buffer = simulator->simulate();
        
        // Compute final FC and lag-FC
        compute_simulated_FC_and_lag();
        
        std::cout << "   Final FC range: [" << FC_sim_buffer.minCoeff() << ", " << FC_sim_buffer.maxCoeff() << "]" << std::endl;
    }
    
    /**
     * @brief Main optimization loop
     */
    OptimizationResult optimize() {
        OptimizationResult result;
        result.error_history.reserve(config.max_iterations / 100);
        
        std::cout << "\n🚀 Starting Hopf optimization..." << std::endl;
        if (config.max_patience == 0) {
            std::cout << "⚡ MATLAB early stopping: Stop on ANY error increase (aggressive)" << std::endl;
        } else {
            std::cout << "🛡️ Patience early stopping: Stop after " << config.max_patience << " checks without improvement" << std::endl;
        }
        
        if (config.matlab_compatible_burnin) {
            std::cout << "🐌 MATLAB mode: Burn-in every iteration for exact compatibility" << std::endl;
        } else {
            std::cout << "🚀 Performance mode: Burn-in once at start, then reuse state" << std::endl;
            simulator->update_GEC(config.gec_matrix);
            simulator->burn_in_only();
        }
        
        auto start_time = std::chrono::high_resolution_clock::now();
        
        double old_error = 1.0;
        double best_error = std::numeric_limits<double>::max();
        int patience_counter = 0;
        bool converged = false;
        
        for (int iter = 1; iter <= config.max_iterations; ++iter) {
            if (iter % 100 == 0) {
                auto current_time = std::chrono::high_resolution_clock::now();
                auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                    current_time - start_time).count();
                std::cout << "   Iteration: " << iter << " (Elapsed: " << elapsed << "ms)" << std::endl;
            }
            
            // Update simulator with current GEC
            simulator->update_GEC(config.gec_matrix);
            
            // Choose simulation method based on burn-in strategy
            if (config.matlab_compatible_burnin) {
                sim_TS_buffer = simulator->simulate();
            } else {
                sim_TS_buffer = simulator->simulate_from_current_state();
            }
            
            // Compute FC metrics
            compute_simulated_FC_and_lag();
            
            // MATLAB: Check convergence every 100 iterations
            if (iter % 100 == 0) {
                double error_now = compute_total_error();
                result.error_history.push_back(error_now);
                
                double improvement_ratio = (old_error - error_now) / error_now;
                std::cout << "      Error: " << error_now << " (improvement: " << improvement_ratio << ")" << std::endl;
                
                // === EARLY STOPPING LOGIC ===
                if (config.max_patience == 0) {
                    // MATLAB mode: Stop on ANY error increase (super aggressive)
                    if (old_error < error_now) {
                        std::cout << "   ⚡ MATLAB early stopping: Error increased - stopping optimization" << std::endl;
                        break;
                    }
                } else {
                    // Patience mode: Stop after max_patience checks without improvement
                    if (error_now < best_error) {
                        best_error = error_now;
                        patience_counter = 0;  // Reset patience on improvement
                        std::cout << "      🎯 New best error: " << best_error << std::endl;
                    } else {
                        patience_counter++;    // Increment patience on no improvement
                        std::cout << "      ⏳ Patience: " << patience_counter << "/" << config.max_patience << std::endl;
                    }
                    
                    // Early stopping with patience
                    if (patience_counter >= config.max_patience) {
                        std::cout << "   🛡️ Patience early stopping: No improvement for " << config.max_patience << " checks" << std::endl;
                        break;
                    }
                }
                
                // === CONVERGENCE CHECK (same for both modes) ===
                if (improvement_ratio >= 0 && improvement_ratio < config.convergence_threshold) {
                    std::cout << "   ✅ Converged! (improvement < " << config.convergence_threshold << ")" << std::endl;
                    converged = true;
                    break;
                }
                
                old_error = error_now;
            }
            
            update_GEC_gradients();
        }

        // Final evaluation after optimization
        perform_final_evaluation();
        
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
        
        std::cout << "\n🏁 Optimization completed!" << std::endl;
        std::cout << "   Total time: " << duration.count() << "ms" << std::endl;
        
        // Fill result
        result.final_GEC = config.gec_matrix;
        result.final_FC_sim = FC_sim_buffer;
        // 保存与 final_FC_sim 完全对应的最后一次模拟序列，避免重新随机模拟导致不一致。
        result.final_simulated_BOLD = sim_TS_buffer;
        result.final_FC_correlation = compute_FC_correlation();
        result.converged = converged;
        result.iterations_completed = std::min(config.max_iterations, 
                                             static_cast<int>(result.error_history.size() * 100));
        result.runtime_seconds = duration.count() / 1000.0;
        
        std::cout << "   Final FC correlation: " << result.final_FC_correlation << std::endl;
        
        return result;
    }

private:
    /**
     * @brief Minimal memory pre-allocation
     */
    void preallocate_memory() {
        int N = config.N;
        int T = config.T;
        
        FC_sim_buffer.resize(N, N);
        COV_sim_buffer.resize(N, N);
        FC_lag_sim_buffer.resize(N, N);
        sim_TS_buffer.resize(N, T);
        sim_centered_buffer.resize(N, T);
        
        // Pre-allocate transpose buffer to avoid repeated allocation in lagged_FC
        transpose_buffer.resize(T, N);
    }
    
    /**
     * @brief Compute empirical targets once at initialization
     */
    void compute_empirical_targets() {
        std::cout << "📊 Computing empirical targets (MATLAB)..." << std::endl;
        
        FC_emp = compute_correlation_matrix(empirical_TS);
        COV_emp = compute_covariance_matrix(empirical_TS);
        FC_lag_emp = compute_lagged_FC(empirical_TS);
        
        std::cout << "   Empirical FC range: [" << FC_emp.minCoeff() << ", " << FC_emp.maxCoeff() << "]" << std::endl;
        std::cout << "   Empirical lag-FC range: [" << FC_lag_emp.minCoeff() << ", " << FC_lag_emp.maxCoeff() << "]" << std::endl;
    }
    
    /**
     * @brief Vectorized correlation matrix computation
     */
    Eigen::MatrixXd compute_correlation_matrix(const Eigen::MatrixXd& data) {
        int N = data.rows();
        int T = data.cols();
        
        // Center the data (reuse buffer)
        sim_centered_buffer = data;
        for (int i = 0; i < N; ++i) {
            double mean_val = sim_centered_buffer.row(i).mean();
            sim_centered_buffer.row(i) = sim_centered_buffer.row(i).array() - mean_val;
        }
        
        // Compute covariance matrix
        Eigen::MatrixXd cov = (sim_centered_buffer * sim_centered_buffer.transpose()) / (T - 1);
        
        // Convert to correlation matrix (vectorized)
        Eigen::VectorXd std_devs = cov.diagonal().array().sqrt();
        Eigen::MatrixXd corr_matrix = cov.array() / (std_devs * std_devs.transpose()).array();
        
        // Handle numerical issues
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                if (!std::isfinite(corr_matrix(i, j))) {
                    corr_matrix(i, j) = (i == j) ? 1.0 : 0.0;
                }
            }
        }
        
        return corr_matrix;
    }
    
    /**
     * @brief Vectorized covariance matrix computation
     */
    Eigen::MatrixXd compute_covariance_matrix(const Eigen::MatrixXd& data) {
        int N = data.rows();
        int T = data.cols();
        
        // Center the data (reuse buffer)
        sim_centered_buffer = data;
        for (int i = 0; i < N; ++i) {
            double mean_val = sim_centered_buffer.row(i).mean();
            sim_centered_buffer.row(i) = sim_centered_buffer.row(i).array() - mean_val;
        }
        
        return (sim_centered_buffer * sim_centered_buffer.transpose()) / (T - 1);
    }
    
    /**
     * @brief Lagged functional connectivity computation
     */
    Eigen::MatrixXd compute_lagged_FC(const Eigen::MatrixXd& data) {
        
        int N = data.rows();
        int T = data.cols();
        int tau = config.tau;
        
        if (tau >= T) {
            return Eigen::MatrixXd::Zero(N, N);
        }
        
        Eigen::MatrixXd lagged_FC(N, N);
        
        // === 【核心修复】：先对输入数据进行行去均值（Center the data）===
        Eigen::MatrixXd centered_data = data;
        for (int i = 0; i < N; ++i) {
            double mean_val = centered_data.row(i).mean();
            centered_data.row(i) = centered_data.row(i).array() - mean_val;
        }
        
        // 现在再转置去过均值的数据
        transpose_buffer = centered_data.transpose(); // T×N
        
        
        // MATLAB: Compute covariance for sigratio
        Eigen::MatrixXd cov_matrix = compute_covariance_matrix(data);

        // MATLAB: Loop through all pairs
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                 // MATLAB: sigratio(i,j)=1/sqrt(COVemp(i,i))/sqrt(COVemp(j,j));
                double sigratio = 1.0 / std::sqrt(cov_matrix(i, i)) / std::sqrt(cov_matrix(j, j));
                
                // MATLAB: [clag lags] = xcov(TS_transpose(:,i),TS_transpose(:,j),Tau);
                // MATLAB: indx=find(lags==Tau);
                // MATLAB: FClag_emp(i,j)=clag(indx)/size(TS_transpose,1);
                
                // Cross-covariance at lag tau (matching MATLAB xcov)
                double clag_sum = 0.0;
                int valid_points = T - tau;
                
                for (int t = 0; t < valid_points; ++t) {
                    // xcov computes: sum(x[t] * y[t+tau])
                    clag_sum += transpose_buffer(t, i) * transpose_buffer(t + tau, j);
                }
                
                // MATLAB: FClag_emp(i,j)=clag(indx)/size(TS_transpose,1);
                double fclag_raw = clag_sum / T;  // Note: T, not valid_points (matches MATLAB)
                
                // MATLAB: FClag_emp=FClag_emp.*sigratio;
                lagged_FC(i, j) = fclag_raw * sigratio;
            }
        }
        
        return lagged_FC;
    }
    
    /**
     * @brief Compute simulated FC and lag-FC
     */
    void compute_simulated_FC_and_lag() {
        FC_sim_buffer = compute_correlation_matrix(sim_TS_buffer);
        COV_sim_buffer = compute_covariance_matrix(sim_TS_buffer);
        FC_lag_sim_buffer = compute_lagged_FC(sim_TS_buffer);
    }
    
    /**
     * @brief Total error computation, matches MATLAB:
     * errornow = mean(mean((FCemp-FCsim).^2)) + mean(mean((FClag_emp-FClagSim).^2));
     */
    double compute_total_error() {
        // MATLAB: mean(mean((FCemp-FCsim).^2))
        double fc_error = (FC_emp - FC_sim_buffer).array().square().mean();
        
        // MATLAB: mean(mean((FClag_emp-FClagSim).^2))
        double lag_error = (FC_lag_emp - FC_lag_sim_buffer).array().square().mean();
        
        // MATLAB: errornow = ... + ...
        return fc_error + lag_error;
    }
    
    /**
     * @brief GEC update with immediate constraint application
     */
    void update_GEC_gradients() {
        int N = config.N;
        
        // MATLAB: for i = 1:N, for j = 1:N
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                // MATLAB: if SC(i,j) ~= 0
                if (config.structural_sc(i, j) != 0) {
                    
                    // MATLAB: GEC(i,j) = GEC(i,j) + learningRateFromFC*(FCemp(i,j)-FCsim(i,j));
                    double fc_error = FC_emp(i, j) - FC_sim_buffer(i, j);
                    config.gec_matrix(i, j) += config.learning_rate_FC * fc_error;
                    
                    // MATLAB: GEC(i,j) = GEC(i,j) + learningRateFromFCtau*(FClag_emp(i,j)-FClagSim(i,j));
                    double lag_error = FC_lag_emp(i, j) - FC_lag_sim_buffer(i, j);
                    config.gec_matrix(i, j) += config.learning_rate_FC_tau * lag_error;
                    
                    // L1 regularization: pushes weights toward zero
                    if (config.alphaL1 > 0.0) {
                        double gec_value = config.gec_matrix(i, j);
                        double sign_of_gec;
                        
                        if (gec_value > 0.0) {
                            sign_of_gec = 1.0;        // Positive weight → reduce it
                        } else if (gec_value < 0.0) {
                            sign_of_gec = -1.0;       // Negative weight → increase it (toward 0)
                        } else {
                            sign_of_gec = 0.0;        // Zero weight → keep it at zero
                        }
                        
                        config.gec_matrix(i, j) -= config.alphaL1 * sign_of_gec;
                    }
                    
                    // MATLAB: If only positives allowed, any negative is set to zero
                    // MATLAB: if flag_cooperativeOnly_YN == true
                    //           if GEC(i,j) < 0
                    //               GEC(i,j) = 0;
                    //           end
                    //         end
                    if (config.cooperative_only) {
                        if (config.gec_matrix(i, j) < 0) {
                            config.gec_matrix(i, j) = 0.0;
                        }
                    }
                }
            }
        }
        
        // MATLAB: Apply max_C normalization ONLY when L1 regularization is NOT used
        // When L1 regularization is active, it controls magnitude naturally
        if (config.alphaL1 == 0.0) {
            // MATLAB: GEC = GEC/max(max(GEC))*maxC;
            double max_val = config.gec_matrix.maxCoeff();
            if (max_val > 0) {
                config.gec_matrix = (config.gec_matrix / max_val) * config.max_C;
            }
        }
        // If alphaL1 > 0.0, skip max_C normalization - L1 regularization controls magnitude
    }
    
    /**
     * @brief Compute final FC correlation
     */
    double compute_FC_correlation() {
        int N = config.N;

        // Extract upper triangular elements using Eigen operations
        std::vector<double> fc_emp_triu, fc_sim_triu;
        fc_emp_triu.reserve(N * (N - 1) / 2);
        fc_sim_triu.reserve(N * (N - 1) / 2);
        
        for (int i = 0; i < N; ++i) {
            for (int j = i + 1; j < N; ++j) {
                fc_emp_triu.push_back(FC_emp(i, j));
                fc_sim_triu.push_back(FC_sim_buffer(i, j));
            }
        }
        
        if (fc_emp_triu.empty()) return 0.0;
        
        // Convert to Eigen vectors for vectorized operations
        Eigen::Map<Eigen::VectorXd> emp_vec(fc_emp_triu.data(), fc_emp_triu.size());
        Eigen::Map<Eigen::VectorXd> sim_vec(fc_sim_triu.data(), fc_sim_triu.size());
        
        // Vectorized correlation computation
        double mean_emp = emp_vec.mean();
        double mean_sim = sim_vec.mean();
        
        Eigen::VectorXd emp_centered = emp_vec.array() - mean_emp;
        Eigen::VectorXd sim_centered = sim_vec.array() - mean_sim;
        
        double numerator = emp_centered.dot(sim_centered);
        double denom_emp = emp_centered.dot(emp_centered);
        double denom_sim = sim_centered.dot(sim_centered);
        
        if (denom_emp < 1e-12 || denom_sim < 1e-12) return 0.0;
        
        return numerator / std::sqrt(denom_emp * denom_sim);
    }
};
