#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

//_OPENMP is defined only when OpenMP is on
#ifdef _OPENMP 
#include <omp.h>
#endif 

#define TOLERANCE 1e-9
#define MAX_ITERATIONS 1000

// A function to get the time- Wall-clock time in seconds  
double get_time(void) {
	#ifdef _OPENMP
		return omp_get_wtime();
	#else 
		struct timespec ts;
		clock_gettime(CLOCK_MONOTONIC, &ts);
		return ts.tv_sec + 1e-9 * ts.tv_nsec;	
	#endif
}

// A function to print the matrix
void print_matrix(int rows, int columns, double *m) {
	int i, j; 
	for (i = 0; i < rows; i++) {
		for (j = 0; j < columns; j++) { 
			printf("%10.6f", m[i * columns + j]);  //m[i*column+j] shows the location index in the array
		}
		printf("\n");
	}
}

//A fuction to scal the rows
int row_scaling(int rows, int columns, double *m, double *rowTarget) {
	int i,j;
	size_t n = (size_t)rows * columns;
	int error = 0;

	/*
 	make every row sum to its target; One row per team (a gropu of GPU threads)
	inside the row, the teams threads share the columns. 
	OpenMP target: run this loop on the GPU
	target: move exection to the GPU
	teams distribute: create many teams, one row per team
	map(alloc:...): this data is already on the GPU,no copy again
	reduction(+:error): combine the teams' error counts at the end
	map(tofrom:error): brings the total back to the CPU	
	*/
		
	#pragma omp target teams distribute map(alloc: m[0:n], rowTarget[0:rows]) map (tofrom: error) reduction(+:error)
	for (i = 0; i < rows; i++ ){
		double sumRow = 0.0;
		#pragma omp parallel for reduction(+:sumRow)  //the threads of this team add up the row together
		for (j = 0; j < columns; j++){
			sumRow += m[(size_t)i * columns + j];
		}		
	
		if (sumRow == 0.0) { // because cannot 'return' out of parallel loop, record the error & check after the loop.
			error += 1;
		}
	
		else {
			double factor = rowTarget[i]/ sumRow;
			#pragma omp parallel for
			for (j = 0; j < columns; j++){
				m[(size_t)i * columns + j] *= factor;
			}
		}	
	}

	if (error != 0) {
		printf("Error: a row sums to 0; cannot scale it.\n");
		return -1; 
	}

	return 0;
}

// A function to scale the columns
int column_scaling(int rows, int columns, double *m, double *colTarget) {
	int i, j;
	size_t n = (size_t) rows * columns;
	int error = 0; 

	/*
 	Give each GPU thread one column and let it walk down. At every step, neighbouring threads 
	(columns j, j+1, j+2 , ...) read neighbouring memory addresses, which GPU combines into one fast read called "coalesced access".
	No two threads touch the same columns, so no reduction is needed and sum + happen in one GPU loop. 
 	Note: CPU: each thread works alone. It wants its own data to sit next to itself in memory, which means walking along a row.
	GPU: threads run in groups of 32 that all execute the same step at the same moment. If the 32 threads ask for 32 neighbouring 
	addresses at once, the GPU combines them into one single read. This is called coalesced access.
	
	teams distribute parallel for: spreads the columns
	over all GPU threads of all teams- one column per thread
	*/

	#pragma omp target teams distribute parallel for map(alloc:m[0:n], colTarget[0:columns]) map(tofrom: error) reduction(+:error)  
	for(j = 0; j < columns; j++) {
		double sumCol = 0.0;
		// each thread walks its column sequentially
		for (i = 0; i < rows; i++){
			sumCol += m[(size_t)i * columns + j];
		}
	
		if (sumCol == 0.0) {
            	error += 1; }

		else {
			double factor = colTarget[j]/ sumCol;
			for(i = 0; i < rows; i++ ) {
				m[(size_t) i * columns + j] *= factor; 
			}		
		}	
	
	}

	if (error) {
        	printf("Error: a column sums to zero, cannot scale it.\n");
        	return -1;
    	}
	return 0; 
}


// A fucntion to calculate the difference betwee the row sums and the row target after scaling the columns
double row_error (int rows, int columns, double *m, double *rowTarget) {

	size_t n = (size_t)rows * columns;
	int i, j =0;
	double worst = 0.0;
	
	/*
	OpenMp target: reduction(max:worst)- the largest team result is kept, and only this one number is copied backt to cpu.
	*/

	#pragma omp target teams distribute map(alloc: m[0:n], rowTarget[0:rows]) map(tofrom: worst) reduction(max:worst)
	for (i = 0; i < rows; i++) {
		double sumRow = 0.0;
		#pragma omp parallel for reduction (+: sumRow)
		for (j = 0; j < columns; j++){
			sumRow += m[(size_t)i * columns + j];
		}
		double diff = fabs(sumRow - rowTarget[i]);
		if (diff > worst) {
			worst = diff;
		}
	}
	return worst;
}

// Sinkhorn Knopp algorithm function
int Sinkhorn_Knopp(int rows, int columns, double *m, double *rowTarget, double *colTarget) {
	
	int iteration;
	for (iteration= 1; iteration <=  MAX_ITERATIONS; iteration++) {

		if (row_scaling(rows, columns, m, rowTarget) != 0) {
			return -1;
		}
		if (column_scaling(rows, columns, m, colTarget) != 0) {
			return -1; 
		}
		
		double error = row_error(rows, columns, m, rowTarget);
		if (error < TOLERANCE) {
			return iteration;  //converged!
		} 
	}

	printf("Warning: did not converged after %d interation.\n", MAX_ITERATIONS);
	return MAX_ITERATIONS;
		
}

// A function that get the matrix, size, and the row and column tagets. 
int get_matrix(int *rowsOutput, int *columnsOutput, double **mOutput, double **rowTargetOutput, double **columnTargetOutput ) {
	int rows, columns, i, j;

	//printf("Enter the number of rows and columns:\n");
	if (scanf("%d %d", &rows, &columns) != 2 || rows <= 0 || columns <= 0) {
		printf("Error: invalid size.\n");
		return 1;
	}	

	// memory allocation
	double *m = malloc ((size_t)rows * columns * sizeof(double));	
	double *rowTarget = malloc (rows * sizeof(double));
	double *colTarget = malloc (columns * sizeof (double));
	
	if (m == NULL || rowTarget == NULL || colTarget == NULL){
		printf("Not enough memory.\n");
		return 1;
	}
	
	// read the matrix
	//printf("Enter the %d x %d matrix (non-negative numbers):\n", rows, columns);
	for (i = 0; i < rows; i++) {
		for (j= 0; j < columns; j++) {
			if (scanf("%lf" , &m[i * columns + j]) != 1 || m [i * columns + j] < 0) { 
				printf("bad or negative matrix entry.\n");
				return 1; 
			}
		}	
	}
	
	// print the rowtargets
	printf("Enter the %d row targets:\n", rows);
	for (i = 0; i < rows; i++) {
		if (scanf("%lf", &rowTarget[i]) != 1 || rowTarget[i] <= 0) {
		    printf("Error: row targets must be positive numbers.\n");
		    return 1;
		}
	    }

	printf("Enter the %d column targets:\n", columns);
	for (j = 0; j < columns; j++) {
		if (scanf("%lf", &colTarget[j]) != 1 || colTarget[j] <= 0) {
	    	printf("Error: column targets must be positive numbers.\n");
	    	return 1;
		}
	}
	
	*rowsOutput = rows;
	*columnsOutput = columns;
	*mOutput = m;
	*rowTargetOutput = rowTarget;
	*columnTargetOutput = colTarget; 
	
	return 0; 
}

// main function
int main(int argc, char *argv[]) {
	
	int i, j, rows, columns;
	double *m, *rowTarget, *colTarget; 


	if (get_matrix(&rows, &columns, &m, &rowTarget, &colTarget) != 0) {
        return 1;
	}	
 
	size_t n = (size_t) rows * columns;
	

	/* Both sets of targets describe the same total amount (the sum of
       	all matrix entries), so they must add up to the same number.    */
	double rowTotal = 0.0;
	double colTotal = 0.0;
	
	for (i = 0; i < rows; i++) {
		rowTotal += rowTarget[i];
	}

	for (j = 0; j < columns; j++) {
		colTotal += colTarget[j];
	}
	
	if (fabs(rowTotal - colTotal) > 1e-12 * rowTotal) {
		printf("Error: row targets sum to %g but column targets sum to %g.\n""They must be equal, otherwise there is no solution.\n", rowTotal, colTotal);
	return 1;
	}

	const char *device = "CPU 'serial build'";
	
	#ifdef _OPENMP
		int onHost = 1;  //on cpu
		#pragma omp target map(from: onHost)  //gpu hets its own copy of onHost, when block is finised, from copies the gpu's value back ito cpus
		{
		onHost = omp_is_initial_device();  //return 1 if run on cpu, 0 on gpu
		}
		device = onHost ? "host CPU (no GPU found)": "GPUs";  //"if onHost is true, use the first text, otherwise the second.
	#endif 

	printf("\nMatrix: %d x %d, running on %s\n", rows, columns, device);
	if (rows <= 10 && columns <= 10) {	// only print small matrices
		print_matrix(rows, columns, m);
	}

	// copy the data to GPU
	double time_start_copyin = get_time();
	#pragma omp target enter data map(to: m[0:n], rowTarget[0:rows], colTarget[0:columns])
	double time_end_copyin = get_time();
	
	int iterations = Sinkhorn_Knopp(rows, columns, m, rowTarget, colTarget);
	double time_end_run_algo = get_time();	
	
	//copy the result back to the cpu and free gpu memory 
	#pragma omp target exit data map(from: m[0:n]) map(delete: rowTarget[0:rows], colTarget[0:columns])
	double time_end_copyout = get_time();
	
	if(iterations < 0) {
		free(m);
		free(rowTarget);
		free(colTarget);
		return 1; 
	}
	

	printf("\nResult after %d iterations:\n", iterations);
	if (rows <= 10 && columns <= 10) {	// only print small matrices
		print_matrix(rows, columns,m);
	}

	// result on CPU		
	double worstRow = 0.0;
	double worstCol = 0.0; 
	
	for(i = 0; i < rows; i++){
		double s = 0.0;
		for(j = 0; j < columns; j++){
			s += m[(size_t)i * columns + j];
		}
		if (fabs(s-rowTarget[i]) > worstRow) {
			worstRow = fabs(s- rowTarget[i]);	
		}
	}

	
	for(j = 0; j < columns ; j++){
		double s = 0.0;
		for(i = 0; i < rows; i++){
			s += m[(size_t)i * columns + j];
		}
		if (fabs(s-colTarget[j]) > worstCol) {
			worstCol = fabs(s- colTarget[j]);	
		}
	}
	
	double time = time_end_run_algo - time_end_copyin;
	printf("Largest row error    : %.3e\n", worstRow);
    	printf("Largest column error : %.3e\n", worstCol);
	printf("Copy to GPU: %0.4f seconds\n", time_end_copyin - time_start_copyin );
	printf("Time %0.4f seconds (%0.3f ms per iterations).\n", time , 1000.0 * time / iterations);
	printf("Copy back to CPU: %0.4f seconds\n", time_end_copyout - time_end_run_algo);
		
	free(m);
	free(rowTarget);
	free(colTarget);
	return 0; 
}
