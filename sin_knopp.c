#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <time.h>

#define TOLERANCE 1e-9
#define MAX_ITERATIONS 1000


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
	for (i = 0; i < rows; i++ ){
		double sumRow = 0.0;
		for (j = 0; j < columns; j++){
			sumRow += m[i * columns + j];
		}		
		
	if (sumRow == 0.0) {
		printf("Error: row %d sums to zero, cannot sacle it.\n", i);
		return -1;
	}

		double factor = rowTarget[i]/ sumRow;
		for (j = 0; j < columns; j++){
			m[i * columns + j] *= factor;
		}
	}
	 
	return 0;
}

// A function to scale the columns
int column_scaling(int rows, int columns, double *m, double *colTarget) {
	int i, j;
	for (j = 0; j < columns; j++ ){
		double sumColumn = 0.0;
		for(i = 0; i < rows; i++){
			sumColumn  = sumColumn +  m[i * columns + j];	
		}
	if (sumColumn == 0.0) {
		printf("Error: column %d sums to zero, coannot scale it.\n", j);
		return -1; 
	}
		double factor = colTarget[j]/sumColumn;	
		for(i = 0; i < rows; i++){
			m[i * columns + j] *=  factor;
		}
	}
	return 0; 
}


// A fucntion to calculate the difference betwee the row sums and the row target after scaling the columns
double row_error (int rows, int columns, double *m, double *rowTarget) {

	int i, j =0;
	double worst = 0.0;
	for (i =0; i < rows; i++) {
		double sumRow = 0.0;
		for (j = 0; j < columns; j++){
			sumRow += m[i * columns + j];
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

// main function
int main(void) {
	
	int rows, columns, i, j;

	printf("Enter the number of rows and columns:\n");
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
	printf("Enter the %d x %d matrix (non-negative numbers):\n", rows, columns);
	for (i = 0; i < rows; i++) {
		for (j= 0; j < columns; j++) {
			if (scanf("%lf" , &m[i * columns + j]) != 1 || m [i * columns + j] < 0) { 
				printf("bad or negative matrix entry.\n");
				return 1; 
			}
		}	
	}

	// read the row and column targets
	double rowTotal = 0.0; 
	double colTotal = 0.0;

	printf("Enter the %d row targets:\n", rows);
 	for (i = 0; i < rows; i++){
		if(scanf("%lf", &rowTarget[i]) != 1 || rowTarget[i] <= 0) {
			printf("Error: row targets must be positive numbers.");
			return 1;
		}
		rowTotal += rowTarget[i];
	}

	
	printf("Enter the %d column targets:\n", columns);
	for (j = 0; j < columns; j++){
		if(scanf("%lf", &colTarget[j]) != 1 || colTarget[j] <= 0) {
			printf("Error: column targets must be positive numbers.");
			return 1;
		}
		colTotal += colTarget[j];
	}

	
	/* Both sets of targets describe the same total amount (the sum of
       	* all matrix entries), so they must add up to the same number.    */
	if (fabs(rowTotal - colTotal) > 1e-12 * rowTotal) {
		printf("Error: row targets sum to %g but column targets sum to %g.\n""They must be equal, otherwise there is no solution.\n", rowTotal, colTotal);
	return 1;
	}


	if (rows <= 10 && columns <= 10) {
		print_matrix(rows, columns, m);
	}

	printf("\nMatrix: %d x %d, running on CPU (serial)\n", rows, columns);
	double time_start = get_time();
	int iterations = Sinkhorn_Knopp(rows, columns, m, rowTarget, colTarget);
	double time = get_time() - time_start;	

	if(iterations < 0) {
		free(m);
		free(rowTarget);
		free(colTarget);
		return 1; 
	}
	

	printf("\nResult after %d iterations:\n", iterations);
	if (rows <= 10 && columns <= 10) {	// only print small matrices
		print_matrix(rows, columns, m);
	}

	double worstRow = 0.0;
	double worstCol = 0.0;

	for(i = 0; i < rows; i++){
		double s = 0.0;
		for(j = 0; j < columns; j++){
			s += m[(size_t)i * columns + j];
		}
		if (fabs(s - rowTarget[i]) > worstRow) worstRow = fabs(s - rowTarget[i]);
	}
	for(j = 0; j < columns; j++){
		double s = 0.0;
		for (i = 0; i < rows; i++) {
			s += m[(size_t)i * columns + j];
		}
		if (fabs(s - colTarget[j]) > worstCol) worstCol = fabs(s - colTarget[j]);
	}

	printf("Largest row error    : %.3e\n", worstRow);
	printf("Largest column error : %.3e\n", worstCol);
	printf("Time %0.4f seconds (%0.3f ms per iterations).\n", time, 1000.0 * time / iterations);


	free(m);
	free(rowTarget);
	free(colTarget);
	
	return 0; 
}
