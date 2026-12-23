package dev.christopping.tensor;

import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.function.BiFunction;
import java.util.function.Function;
import java.util.function.Predicate;
import java.util.stream.Collectors;
import java.util.stream.IntStream;
import java.util.stream.LongStream;

public class Matrix<T> extends Tensor<T> {

    protected Matrix() {
        super();
    }

    protected Matrix(Map<Index, T> map) {
        super(map);
    }

    /**
     * Creates a new {@code Matrix} from a nested list of rows
     * <p>
     * The width of the matrix is taken from the first row
     *
     * @param nestedList list of rows, each a list of values
     * @param <T>        the type of values contained in this matrix
     * @return The new matrix
     */
    public static <T> Matrix<T> of(List<List<T>> nestedList) {
        Matrix<T> matrix = new Matrix<>();
        for (int y = 0; y < nestedList.size(); y++) {
            for (int x = 0; x < nestedList.get(0).size(); x++) {
                matrix.set(nestedList.get(y).get(x), x, y);
            }
        }
        return matrix;
    }

    /**
     * Creates a new {@code Matrix} from a nested array of rows
     * <p>
     * The width of the matrix is taken from the first row
     *
     * @param nestedArray array of rows, each an array of values
     * @param <T>         the type of values contained in this matrix
     * @return The new matrix
     */
    public static <T> Matrix<T> of(T[][] nestedArray) {
        Matrix<T> matrix = new Matrix<>();
        for (int y = 0; y < nestedArray.length; y++) {
            for (int x = 0; x < nestedArray[0].length; x++) {
                matrix.set(nestedArray[y][x], x, y);
            }
        }
        return matrix;
    }

    /**
     * Creates a new {@code Matrix} comprising the same uniform value for all indices
     *
     * @param value the value to be set at all indices
     * @param x     the width of the matrix
     * @param y     the height of the matrix
     * @param <T>   the type of values contained in this matrix
     * @return The new matrix
     * @throws IllegalArgumentException if either dimension is negative
     */
    public static <T> Matrix<T> fill(T value, long x, long y) {
        if (x < 0 || y < 0) throw new IllegalArgumentException("x and y must both be positive");
        return Tensor.fill(value, x, y).toMatrix();
    }

    /**
     * Creates a new {@code Matrix} comprising the same uniform value for all indices
     *
     * @param value the value to be set at all indices
     * @param x     the width of the matrix
     * @param y     the height of the matrix
     * @param <T>   the type of values contained in this matrix
     * @return The new matrix
     * @throws IllegalArgumentException if either dimension is negative
     */
    public static <T> Matrix<T> fill(T value, int x, int y) {
        return fill(value, x, (long) y);
    }

    /**
     * Sets the value at a given pair of coordinates
     *
     * @param element     the value of the element to be set
     * @param coordinates the x (column) and y (row) coordinates at which to set the value
     * @throws IllegalArgumentException if there are not exactly 2 coordinates
     */
    @Override
    public void set(T element, long... coordinates) {
        if (coordinates.length != 2) throw new IllegalArgumentException("Element requires 2 coordinates");
        super.set(element, coordinates);
    }

    /**
     * Sets the value at a given pair of coordinates
     *
     * @param element     the value of the element to be set
     * @param coordinates the x (column) and y (row) coordinates at which to set the value
     * @throws IllegalArgumentException if there are not exactly 2 coordinates
     */
    @Override
    public void set(T element, int... coordinates) {
        if (coordinates.length != 2) throw new IllegalArgumentException("Element requires 2 coordinates");
        super.set(element, coordinates);
    }

    /**
     * Returns the present elements whose coordinate in the given dimension is equal to the given index, i.e. a single column or row
     *
     * @param dimension the dimension to constrain, where 0 selects a column and 1 selects a row
     * @param index     the position of the column or row
     * @return the list of elements in index order, without any non-present elements
     * @throws IllegalArgumentException if the matrix is empty, or if the dimension or index exceeds the matrix
     */
    public List<T> getVector(int dimension, long index) {
        if (dimension >= order() || isEmpty())
            throw new IllegalArgumentException("Dimension exceeds matrix dimension");
        if (index >= size(dimension))
            throw new IllegalArgumentException("Index exceeds matrix size in given dimension");

        return map.entrySet().stream()
                .filter(entry -> entry.getKey().get(dimension) == index)
                .sorted(Map.Entry.comparingByKey())
                .map(Map.Entry::getValue)
                .collect(Collectors.toList());
    }

    /**
     * Returns the number of dimensions (i.e. order) of the matrix, which is always 2 even if the matrix is empty
     *
     * @return the order
     */
    @Override
    public int order() {
        return 2;
    }

    /**
     * Returns the width of the matrix, i.e. the number of columns up to the last present element
     *
     * @return the width
     */
    public long width() {
        return size(0);
    }

    /**
     * Returns the height of the matrix, i.e. the number of rows up to the last present element
     *
     * @return the height
     */
    public long height() {
        return size(1);
    }

    /**
     * Converts the matrix to a nested list of rows, where non-present elements are null
     *
     * @return the list of rows
     */
    public List<List<T>> toNestedList() {
        return LongStream.range(0, height())
                .mapToObj(y -> LongStream.range(0, width()).mapToObj(x -> get(x, y)).collect(Collectors.toList()))
                .collect(Collectors.toList());
    }

    /**
     * Inserts a column into this matrix, shifting any columns at or after the given position one place to the right
     *
     * @param column the elements of the column, from top to bottom
     * @param x      the position at which to insert the column
     */
    public void insertColumn(List<T> column, long x) {
        Map<Index, T> shiftedMap = map.entrySet().stream()
                .map(entry -> {
                    List<Long> coordinates = Arrays.stream(entry.getKey().coordinates())
                            .boxed()
                            .collect(Collectors.toList());
                    long columnIndex = coordinates.get(0);
                    if (columnIndex >= x) {
                        coordinates.set(0, columnIndex + 1L);
                        return Map.entry(Index.of(coordinates), entry.getValue());
                    } else {
                        return entry;
                    }
                }).collect(Collectors.toMap(Map.Entry::getKey, Map.Entry::getValue));

        IntStream.range(0, column.size())
                .forEach(y -> shiftedMap.put(Index.of(x, y), column.get(y)));

        map.clear();
        map.putAll(shiftedMap);
    }

    /**
     * Adds a column to the right-hand side of this matrix
     *
     * @param column the elements of the column, from top to bottom
     */
    public void appendColumn(List<T> column) {
        insertColumn(column, width());
    }

    /**
     * Inserts a row into this matrix, shifting any rows at or after the given position one place down
     *
     * @param row the elements of the row, from left to right
     * @param y   the position at which to insert the row
     */
    public void insertRow(List<T> row, long y) {
        Map<Index, T> shiftedMap = map.entrySet().stream()
                .map(entry -> {
                    List<Long> coordinates = Arrays.stream(entry.getKey().coordinates())
                            .boxed()
                            .collect(Collectors.toList());
                    long rowIndex = coordinates.get(1);
                    if (rowIndex >= y) {
                        coordinates.set(1, rowIndex + 1L);
                        return Map.entry(Index.of(coordinates), entry.getValue());
                    } else {
                        return entry;
                    }
                }).collect(Collectors.toMap(Map.Entry::getKey, Map.Entry::getValue));

        IntStream.range(0, row.size())
                .forEach(x -> shiftedMap.put(Index.of(x, y), row.get(x)));

        map.clear();
        map.putAll(shiftedMap);
    }

    /**
     * Adds a row to the bottom of this matrix
     *
     * @param row the elements of the row, from left to right
     */
    public void appendRow(List<T> row) {
        insertRow(row, height());
    }

    @Override
    public Matrix<T> backfill(T element) {
        return super.backfill(element).toMatrix();
    }

    @Override
    public Matrix<T> transpose() {
        return super.transpose().toMatrix();
    }

    @Override
    public Matrix<T> filter(Predicate<T> predicate) {
        return super.filter(predicate).toMatrix();
    }

    @Override
    public <S> Matrix<S> compute(Function<T, S> computeFunction) {
        return super.compute(computeFunction).toMatrix();
    }

    @Override
    public <S> Matrix<S> computeWithIndices(Function<Map.Entry<Index, T>, S> computeFunction) {
        return super.computeWithIndices(computeFunction).toMatrix();
    }

    @Override
    public <S, U> Matrix<S> piecewise(BiFunction<T, U, S> piecewiseFunction, Tensor<U> other) {
        return super.piecewise(piecewiseFunction, other).toMatrix();
    }

    @Override
    public Matrix<T> slice(Map<Integer, Long> constraints) {
        return super.slice(constraints).toMatrix();
    }

    @Override
    public <S> Matrix<S> expect(Class<S> type) {
        return super.expect(type).toMatrix();
    }

    @Override
    public Matrix<T> extract(Index min, Index max) {
        return super.extract(min, max).toMatrix();
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (o == null || getClass() != o.getClass()) return false;
        Matrix<?> matrix = (Matrix<?>) o;

        return map == matrix.map || (map.equals(matrix.map));
    }

}
