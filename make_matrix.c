/*make_matrix.c  -  write a test matrix file for sinkhorn
 *
 *  * The file has the same format that sinkhorn.c reads:
 *   *     rows columns
 *    *     the matrix, one row per line
 *     *     the row targets
 *      *     the column targets
 *       *
 *        * Entries are random numbers between 0.1 and 10.
 *         * Every row target is 1; every column target is rows/columns,
 *          * so both lists add up to the same total (rows).
 *           * srand(1) means the same size always gives the same file.
 *            *
 *             * Compile:  gcc -O2 -Wall -o make_matrix make_matrix.c
 *              * Use:      ./make_matrix 2000 2000 > matrix_2000.txt
 *               */

#include <stdio.h>
#include <stdlib.h>

int main(int argc, char *argv[])
{
    int rows, columns, i, j;

    if (argc != 3) {
        fprintf(stderr, "Usage: %s rows columns > file.txt\n", argv[0]);
        return 1;
    }
    rows = atoi(argv[1]);
    columns = atoi(argv[2]);
    if (rows <= 0 || columns <= 0) {
        fprintf(stderr, "Error: rows and columns must be positive.\n");
        return 1;
    }

    srand(1);
    printf("%d %d\n", rows, columns);

    for (i = 0; i < rows; i++) {
        for (j = 0; j < columns; j++) {
            double value = 0.1 + 9.9 * rand() / (double)RAND_MAX;
            printf("%.6f ", value);
        }
        printf("\n");
    }

    for (i = 0; i < rows; i++) {
        printf("1 ");
    }
    printf("\n");

    for (j = 0; j < columns; j++) {
        printf("%.17g ", (double)rows / columns);
    }
    printf("\n");

    return 0;
}

