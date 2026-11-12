#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

//_OPENACC is defined only when compiling with -acc
#ifdef _OPENACC 
#include <openacc.h>
#endif 

#define TOLERANCE 1e-9
#define MAX_ITERATIONS 1000

// A function to get the time since openacc does not have its own timer. 
double get_time(void) {
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec + 1e-9 * ts.tv_nsec;	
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
	int error = 0;

	/*
	   Embarrisingly parallel: each row sums its;
	   The j value is shared and can be overwrite each other's counter; 
	   Private(j) makes a separate copy of j for each thread.
	   sumRow & factor are defined inside the loop so they have their own copies.
	   Give each thread its own error flag and add them together at the end because cannot break in the middle of prallel loop
	*/
		
	#pragma omp parallel for private(j) reduction(+:error)
	for (i = 0; i < rows; i++ ){
		double sumRow = 0.0;
		for (j = 0; j < columns; j++){
			sumRow += m[(size_t)i * columns + j];
		}		
	
	if (sumRow == 0.0) { // because cannot 'return' out of parallel loop, record the error & check after the loop.
		error = 1;
		continue;
	}

		double factor = rowTarget[i]/ sumRow;
		for (j = 0; j < columns; j++){
			m[(size_t)i * columns + j] *= factor;
		}
	}

	printf("End of row scaling in OpenMP.\n");
	end_time = omp_get_wtime();
	elapsed_time = end_time - start_time; 
	printf("Time for row scaling with OpenMP in %.3f ms.\n", elapsed_time * 1000.0); 	
		
	if (error != 0) {
		printf("Error: a row sums to 0; cannot scale it.\n");
		return -1; 
	}

	return 0;
}

// A function to scale the columns
int column_scaling(int rows, int columns, double *m, double *colTarget, double *colSum) {
	int i, j;
	
	printf("Start of column scaling in OpenMP.\n");
	for (j = 0; j < columns; j++){
		colSum[j] = 0.0;
	}
	
	start_time = omp_get_wtime();
	#pragma omp parallel for private(j) reduction(+:colSum[:columns])  
	for(i = 0; i < rows; i++) {
		for (j = 0; j < columns; j++){
			colSum[j] += m[(size_t)i * columns + j];
		}
	}
	
	// one factor per column- short loop not parallelized	
	for (j = 0; j < columns; j++) {
		if(colSum[j] == 0.0) {
			printf("Error: column %d sums to zero, cannot salce it.\n", j);
			return -1;
		}
		colSum[j] = colTarget[j] / colSum[j]; 
	}
		
	// Each thread scales its own rows
	#pragma omp parallel for private(j) 
	for(i = 0; i < rows; i++ ) {
		for(j = 0; j < columns; j++) { 
			m[(size_t) i * columns + j] *= colSum[j]; 
		}
	}
	
	printf("End of column scaling in OpenMP.\n");
	end_time = omp_get_wtime();
	elapsed_time = end_time - start_time;
	printf("Time for column scaling with OpenMP in %.3f ms.\n", elapsed_time * 1000.0);		

	return 0; 
}


// A fucntion to calculate the difference betwee the row sums and the row target after scaling the columns
double row_error (int rows, int columns, double *m, double *rowTarget) {

	int i, j =0;
	double worst = 0.0;
	
	/*
 	Each thread computes row sums for its rows and keeps its own worst.
	At the end, OpenMP keeps the largest one. 
	This uses the same idea as the + reduction, with max in place of add.
	*/

	#pragma omp prallel for private(j) reduction(max:worst)
	for (i = 0; i < rows; i++) {
		double sumRow = 0.0;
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
int Sinkhorn_Knopp(int rows, int columns, double *m, double *rowTarget, double *colTarget, double *colSum) {
	
	int iteration;
	for (iteration= 1; iteration <=  MAX_ITERATIONS; iteration++) {

		if (row_scaling(rows, columns, m, rowTarget) != 0) {
			return -1;
		}
		if (column_scaling(rows, columns, m, colTarget, colSum) != 0) {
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
int get_matrix(int *rowsOutput, int *columnsOutput, double *mOutput, double *rowTargetOutput, double *columnTargetOutput ) {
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
	rowTargetOutput = rowTarget;
	columnTargetOutput = columnTarget; 
	
	return 0; 
}

// main function
int main(void) {
	
	int i; j; rows; columns;
	double *m; *rowTarget; *columnTarget; 

	size_t n = (size_t) rows * columns;	
 
	/*double *colSum = malloc (oi egt) columns * size f(double));
    	
	if (colSum == NULL) {
        	printf("Error: could not allocate memory.\n");
        	return 1;
*/

	/* Both sets of targets describe the same total amount (the sum of
       	all matrix entries), so they must add up to the same number.    */
	double rowTotal = 0.0;
	double colTotal = 0.0;
	
	for (i = 0; i < rows; i++) {
		rowTotal += rowTarget[i];
	}

	for (j = 0; j < columns; j++) {
		colTarget += colTarget[j];
	}
	
	if (fabs(rowTotal - colTotal) > 1e-12 * rowTotal) {
		printf("Error: row targets sum to %g but column targets sum to %g.\n""They must be equal, otherwise there is no solution.\n", rowTotal, colTotal);
	return 1;
	}

	const char *device = "CPU 'serial build'";
	
	#ifdef _OPENACC
		acc_init(acc_get_device_type());
		device = (acc_get_device_type == acc_device_host) ? "host no GPU found" : "GPU"; //true (running on the CPU) -> host (no GPU found) & false (running on a GPU) -> GPU
	#endif 

	printf("\nMatrix: %d x %d, running on %s\n", rows, columns, device);
	if (rows <= 10 && columns <= 10) {	// only print small matrices
		print_matrix(rows, columns, m);
		print_matrix(m,rows, colums);
	}

	// copy the data to GPU
	double time_start_copyin = get_time();
	#pragma acc enter data copyin(m[0:n], rowTarget[0:rows], colTarget[0:columns])
	double time_end_copyin = get_time();
	
	int iterations = Sinkhorn_Knopp(rows, columns, m, rowTarget, colTarget, colSum);
	double time_end_run_algo = get_time();	
	
	#pragma acc exit data copyout(m[0:n], rowTarget[0:rows], colTarget[0:columns])
	double time_end_copyout = get_time();
	
	if(iterations < 0) {
		free(m);
		free(rowTarget);
		free(colTarget);
		return 1; 
	}
	

	printf("\nResult after %d iterations:\n", iterations);
	if (rows <= 10 && columns <= 10) {	// only print small matrices
		print_matrix(rows, columns, m);
		print_matrix(m,rows, colums);
	}

	// result on CPU		
	double worstRow = 0.0;
	double worstCol = 0.0; 
	
	for(i = 0; i < rows; i++){
		double s = 0.0;
		for(j = 0; j < columns; j++){
			s += m[(size_t)i * columns + j];
		}
		if (fabs(s-rowTarget[j]) > worstCol) {
			worstRow = fabs(s- rowTarget[i]);	
		}
	}

	
	for(j = 0; j < columns ; j++){
		double s = 0.0;
		for(j = 0; i < rows; i++){
			s += m[(size_t)i * columns + j];
		}
		if (fabs(s-colTarget[j]) > worstCol) {
			worstRow = fabs(s- colTarget[i]);	
		}
	}

		
/*
	printf("\nColumn sums(target):\n");	
	for(j = 0; j < columns; j++){
		double s = 0.0;
		for (i = 0; i < rows; i++) {
			s += m[i * columns +j];
		}
		printf("%0.6f, %0.6f \n", s, colTarget[j]);

	}

	printf("\n");
*/

	free(m);
	free(rowTarget);
	free(colTarget);
	free(colSum);	
	return 0; 
}
