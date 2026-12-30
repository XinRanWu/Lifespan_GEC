#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION

#include <Python.h>
#include <numpy/arrayobject.h>
#include "hopf_config.hpp"
#include "hopf_simulation.hpp"
#include "hopf_optimization.hpp"

// =============================================================================
// PYTHON INTERFACE UTILITIES
// =============================================================================

/**
 * @brief Convert NumPy array to Eigen matrix
 */
Eigen::MatrixXd numpy_to_eigen_matrix(PyArrayObject* array) {
    int rows = PyArray_DIM(array, 0);
    int cols = PyArray_DIM(array, 1);
    
    Eigen::MatrixXd matrix(rows, cols);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            double* data_ptr = (double*)PyArray_GETPTR2(array, i, j);
            matrix(i, j) = *data_ptr;
        }
    }
    return matrix;
}

/**
 * @brief Convert NumPy array to Eigen vector
 */
Eigen::VectorXd numpy_to_eigen_vector(PyArrayObject* array) {
    int size = PyArray_DIM(array, 0);
    
    Eigen::VectorXd vector(size);
    for (int i = 0; i < size; i++) {
        double* data_ptr = (double*)PyArray_GETPTR1(array, i);
        vector(i) = *data_ptr;
    }
    return vector;
}

/**
 * @brief Convert Eigen matrix to NumPy array
 */
PyObject* eigen_matrix_to_numpy(const Eigen::MatrixXd& matrix) {
    npy_intp dims[2] = {static_cast<npy_intp>(matrix.rows()), 
                        static_cast<npy_intp>(matrix.cols())};
    PyObject* array = PyArray_EMPTY(2, dims, NPY_FLOAT64, 0);
    PyArrayObject* np_array = (PyArrayObject*)array;
    
    for (int i = 0; i < matrix.rows(); i++) {
        for (int j = 0; j < matrix.cols(); j++) {
            double* data_ptr = (double*)PyArray_GETPTR2(np_array, i, j);
            *data_ptr = matrix(i, j);
        }
    }
    
    return array;
}

// Return a matrix in row-major order as a one-dimensional NumPy array.  This
// avoids MATLAB's automatic conversion bug for non-square Python ndarrays.
PyObject* eigen_matrix_to_numpy_flat(const Eigen::MatrixXd& matrix) {
    npy_intp dims[1] = {static_cast<npy_intp>(matrix.size())};
    PyObject* array = PyArray_EMPTY(1, dims, NPY_FLOAT64, 0);
    auto* np_array = reinterpret_cast<PyArrayObject*>(array);
    auto* data = static_cast<double*>(PyArray_DATA(np_array));
    for (int i = 0; i < matrix.rows(); ++i) {
        for (int j = 0; j < matrix.cols(); ++j) {
            data[static_cast<size_t>(i) * matrix.cols() + j] = matrix(i, j);
        }
    }
    return array;
}

// =============================================================================
// HOPF SIMULATION FUNCTION
// =============================================================================

static PyObject* hopf_simulate(PyObject* self, PyObject* args) {
    PyObject* GEC_py;
    PyObject* frequencies_py;
    int T;
    int noise_type = 1;     // Default: NOISE_NORMAL
    unsigned int seed = 42; // Default RNG seed
    double TR, sigma, a;
    int matlab_burnin = 0;  // Default: performance mode
    
    if (!PyArg_ParseTuple(args, "OOiddd|iI", 
                          &GEC_py, &frequencies_py, &T, &TR, &sigma, &a, &noise_type, &seed)) {
        PyErr_SetString(PyExc_TypeError, 
            "Expected: GEC(NxN), frequencies(N), T(int), TR(float), sigma(float), a(float), [noise_type(int)]");
        return NULL;
    }
    
    // Convert inputs
    PyArrayObject* GEC_array = (PyArrayObject*)PyArray_FROM_OTF(GEC_py, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);
    PyArrayObject* freq_array = (PyArrayObject*)PyArray_FROM_OTF(frequencies_py, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);
    
    if (GEC_array == NULL || freq_array == NULL) {
        Py_XDECREF(GEC_array);
        Py_XDECREF(freq_array);
        PyErr_SetString(PyExc_ValueError, "Failed to convert input arrays");
        return NULL;
    }
    
    try {
        // Convert to Eigen
        Eigen::MatrixXd GEC = numpy_to_eigen_matrix(GEC_array);
        Eigen::VectorXd frequencies = numpy_to_eigen_vector(freq_array);
        
        // Setup configuration
        HopfConfig config;
        config.N = GEC.rows();
        config.T = T;
        config.TR = TR;
        config.sigma = sigma;
        config.a = a;
        config.noise = static_cast<HopfConfig::Noise>(noise_type);
        config.seed = seed;
        config.matlab_compatible_burnin = (matlab_burnin != 0);
        config.gec_matrix = GEC;
        config.regional_frequencies = frequencies;
        
        // Create simulator and run
        HopfSimulator simulator(config);
        Eigen::MatrixXd sim_TS = simulator.simulate();
        
        // Clean up input arrays
        Py_DECREF(GEC_array);
        Py_DECREF(freq_array);
        
        // Convert result to NumPy
        return eigen_matrix_to_numpy(sim_TS);
        
    } catch (const std::exception& e) {
        Py_DECREF(GEC_array);
        Py_DECREF(freq_array);
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return NULL;
    }
}

// =============================================================================
// HOPF OPTIMIZATION FUNCTION
// =============================================================================

static PyObject* hopf_optimize(PyObject* self, PyObject* args) {
    PyObject* TS_py;                    // N×T empirical BOLD timeseries
    PyObject* SC_py;                    // N×N structural connectivity
    PyObject* frequencies_py;           // N×1 regional frequencies
    double TR;                          // Repetition time
    int cooperative_only = 1;           // Cooperative-only flag
    int matlab_burnin = 0;              // Burn-in mode: 0=performance, 1=MATLAB
    
    // Optional optimization parameters with defaults
    double learning_rate_FC = 0.0002;
    double learning_rate_FC_tau = 0.00004;
    double max_C = 0.1;
    int max_iterations = 5000;
    double convergence_threshold = 0.001;
    double sigma = 0.01;
    double a = -0.02;
    int tau = 1;
    double alphaL1 = 0.0;
    int max_patience = 0;

    if (!PyArg_ParseTuple(args, "OOOd|iidddidddidi", 
                          &TS_py, &SC_py, &frequencies_py, &TR, 
                          &cooperative_only, &matlab_burnin,
                          &learning_rate_FC, &learning_rate_FC_tau, &max_C, 
                          &max_iterations, &convergence_threshold, &sigma, &a,
                          &tau, &alphaL1, &max_patience)) {
        PyErr_SetString(PyExc_TypeError, 
            "Expected: TS(NxT), SC(NxN), frequencies(N), TR(float), [cooperative_only(int), matlab_burnin(int), ...]");
        return NULL;
    }
    
    // Convert inputs
    PyArrayObject* TS_array = (PyArrayObject*)PyArray_FROM_OTF(TS_py, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);
    PyArrayObject* SC_array = (PyArrayObject*)PyArray_FROM_OTF(SC_py, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);
    PyArrayObject* freq_array = (PyArrayObject*)PyArray_FROM_OTF(frequencies_py, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);
    
    if (TS_array == NULL || SC_array == NULL || freq_array == NULL) {
        Py_XDECREF(TS_array);
        Py_XDECREF(SC_array);
        Py_XDECREF(freq_array);
        PyErr_SetString(PyExc_ValueError, "Failed to convert input arrays");
        return NULL;
    }
    
    // Validate dimensions
    int N = PyArray_DIM(TS_array, 0);
    int T = PyArray_DIM(TS_array, 1);
    
    if (PyArray_DIM(SC_array, 0) != N || PyArray_DIM(SC_array, 1) != N) {
        Py_DECREF(TS_array);
        Py_DECREF(SC_array);
        Py_DECREF(freq_array);
        PyErr_SetString(PyExc_ValueError, "SC matrix must be NxN where N matches TS rows");
        return NULL;
    }
    
    if (PyArray_DIM(freq_array, 0) != N) {
        Py_DECREF(TS_array);
        Py_DECREF(SC_array);
        Py_DECREF(freq_array);
        PyErr_SetString(PyExc_ValueError, "Frequencies must be length N");
        return NULL;
    }
    
    try {
        // Convert to Eigen
        Eigen::MatrixXd TS = numpy_to_eigen_matrix(TS_array);
        Eigen::MatrixXd SC = numpy_to_eigen_matrix(SC_array);
        Eigen::VectorXd regional_frequencies = numpy_to_eigen_vector(freq_array);
        
        std::cout << "🎉 Starting clean Hopf optimization!" << std::endl;
        std::cout << "   N=" << N << ", T=" << T << ", TR=" << TR << std::endl;
        std::cout << "   Frequency range: [" << regional_frequencies.minCoeff() 
                  << ", " << regional_frequencies.maxCoeff() << "] Hz" << std::endl;
        std::cout << "   Cooperative only: " << (cooperative_only ? "Yes" : "No") << std::endl;
        std::cout << "   Burn-in: " << (matlab_burnin ? "Every iteration (MATLAB exact)" : "Once only (fast)") << std::endl;
        std::cout << "   L1 regularization: " << alphaL1 << std::endl;
        std::cout << "   Early stopping: " << (max_patience == 0 ? "MATLAB aggressive" : "Patience-based") << std::endl;
        if (max_patience > 0) {
            std::cout << "   Max patience: " << max_patience << std::endl;
        }
        
        // Setup optimization configuration
        HopfConfig opt_config;
        opt_config.learning_rate_FC = learning_rate_FC;
        opt_config.learning_rate_FC_tau = learning_rate_FC_tau;
        opt_config.max_C = max_C;
        opt_config.max_iterations = max_iterations;
        opt_config.convergence_threshold = convergence_threshold;
        opt_config.cooperative_only = (cooperative_only != 0);
        opt_config.matlab_compatible_burnin = (matlab_burnin != 0);
        opt_config.sigma = sigma;
        opt_config.a = a;
        opt_config.tau = tau;
        opt_config.alphaL1 = alphaL1;
        opt_config.max_patience = max_patience;
        
        // Create optimizer and run
        HopfOptimizer optimizer(TS, SC, regional_frequencies, TR, opt_config);
        OptimizationResult result = optimizer.optimize();
        
        std::cout << "\n🎉 OPTIMIZATION COMPLETE!" << std::endl;
        std::cout << "   Runtime: " << result.runtime_seconds << " seconds" << std::endl;
        std::cout << "   Final FC correlation: " << result.final_FC_correlation << std::endl;
        std::cout << "   Iterations: " << result.iterations_completed << std::endl;
        std::cout << "   Converged: " << (result.converged ? "Yes" : "No") << std::endl;
        
        // Clean up input arrays
        Py_DECREF(TS_array);
        Py_DECREF(SC_array);
        Py_DECREF(freq_array);
        
        // Create output tuple: (GEC, FC_corr, FCsim, BOLD_simulated, runtime, converged)
        PyObject* GEC_py = eigen_matrix_to_numpy(result.final_GEC);
        PyObject* FC_corr_py = PyFloat_FromDouble(result.final_FC_correlation);
        PyObject* FCsim_py = eigen_matrix_to_numpy(result.final_FC_sim);
        PyObject* BOLD_simulated_py = eigen_matrix_to_numpy_flat(result.final_simulated_BOLD);
        PyObject* runtime_py = PyFloat_FromDouble(result.runtime_seconds);
        PyObject* converged_py = PyBool_FromLong(result.converged ? 1 : 0);
        
        PyObject* output_tuple = PyTuple_New(6);
        PyTuple_SetItem(output_tuple, 0, GEC_py);
        PyTuple_SetItem(output_tuple, 1, FC_corr_py);
        PyTuple_SetItem(output_tuple, 2, FCsim_py);
        PyTuple_SetItem(output_tuple, 3, BOLD_simulated_py);
        PyTuple_SetItem(output_tuple, 4, runtime_py);
        PyTuple_SetItem(output_tuple, 5, converged_py);
        
        return output_tuple;
        
    } catch (const std::exception& e) {
        Py_DECREF(TS_array);
        Py_DECREF(SC_array);
        Py_DECREF(freq_array);
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return NULL;
    }
}

// =============================================================================
// PYTHON MODULE DEFINITION
// =============================================================================

static PyMethodDef HopfMethods[] = {
    {
        "simulate",
        hopf_simulate,
        METH_VARARGS,
        "Run Hopf oscillator simulation. Returns: timeseries(NxT)\n"
        "Args: GEC(NxN), frequencies(N), T(int), TR(float), sigma(float), a(float), [noise_type(int), matlab_burnin(int)]"
    },
    {
        "optimize",
        hopf_optimize,
        METH_VARARGS,
        "Run Hopf model optimization. Returns: (GEC, FC_corr, FCsim, BOLD_simulated, runtime, converged)\n"
        "Args: TS(NxT), SC(NxN), frequencies(N), TR(float), [cooperative_only(int), matlab_burnin(int), ...]"
    },
    {NULL, NULL, 0, NULL}  // Sentinel
};

static struct PyModuleDef HopfModule = {
    PyModuleDef_HEAD_INIT,
    "hopf",
    "Hopf oscillator for brain dynamics simulation and optimization\n"
    "Burn-in options:\n"
    "- matlab_burnin=0: Fast mode (burn-in once, reuse state)\n"
    "- matlab_burnin=1: MATLAB exact (burn-in every iteration)",
    -1,
    HopfMethods
};

PyMODINIT_FUNC PyInit_hopf(void) {
    import_array();
    return PyModule_Create(&HopfModule);
}
