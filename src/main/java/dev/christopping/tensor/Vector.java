package dev.christopping.tensor;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.BiFunction;
import java.util.function.BinaryOperator;
import java.util.function.Function;
import java.util.function.Predicate;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

public class Vector<T> extends Tensor<T> {

    protected Vector(Map<Index, T> map) {
        super(map);
    }

    /**
     * Creates a new {@code Vector} comprising the values of the list, in order
     *
     * @param list list of values, none of which can be null
     * @param <T>  the type of values contained in this vector
     * @return The new vector
     */
    public static <T> Vector<T> of(List<T> list) {
        Map<Index, T> map = IntStream.range(0, list.size())
                .mapToObj(i -> Map.entry(Index.of(i), list.get(i)))
                .collect(Collectors.toMap(Map.Entry::getKey, Map.Entry::getValue));
        return new Vector<>(map);
    }

    /**
     * Creates a new {@code Vector} comprising the values provided, in order
     *
     * @param array the values, none of which can be null
     * @param <T>   the type of values contained in this vector
     * @return The new vector
     */
    public static <T> Vector<T> of(T... array) {
        Map<Index, T> map = IntStream.range(0, array.length)
                .mapToObj(i -> Map.entry(Index.of(i), array[i]))
                .collect(Collectors.toMap(Map.Entry::getKey, Map.Entry::getValue));
        return new Vector<>(map);
    }

    /**
     * Creates a new {@code Vector} comprising the same uniform value for all indices
     *
     * @param value the value to be set at all indices
     * @param size  the size of the vector
     * @param <T>   the type of values contained in this vector
     * @return The new vector
     * @throws IndexOutOfBoundsException if the size is negative
     */
    public static <T> Vector<T> fill(T value, long size) {
        if (size < 0) throw new IndexOutOfBoundsException("Size must be positive");
        return Tensor.fill(value, size).toVector();
    }

    /**
     * Creates a new {@code Vector} comprising the same uniform value for all indices
     *
     * @param value the value to be set at all indices
     * @param size  the size of the vector
     * @param <T>   the type of values contained in this vector
     * @return The new vector
     * @throws IndexOutOfBoundsException if the size is negative
     */
    public static <T> Vector<T> fill(T value, int size) {
        return fill(value, (long) size);
    }

    /**
     * Returns the size of the vector, i.e. the number of positions up to the last present element
     *
     * @return the size
     */
    public long size() {
        return size(0);
    }

    @Override
    public Vector<T> backfill(T element) {
        return super.backfill(element).toVector();
    }

    /**
     * Adds an element to the end of this vector
     *
     * @param element the element to add
     */
    public void push(T element) {
        map.put(Index.of(size()), element);
    }

    /**
     * Removes the last present element from this vector and returns it
     *
     * @return the removed element, or null if the vector is empty
     */
    public T pop() {
        Index toPop = map.entrySet().stream()
                .max(Map.Entry.comparingByKey())
                .map(Map.Entry::getKey)
                .orElse(Index.of());
        return map.remove(toPop);
    }

    /**
     * Removes the first present element from this vector and returns it, moving all remaining elements down by one index
     *
     * @return the removed element, or null if the vector is empty
     */
    public T shift() {
        Index toShift = map.entrySet().stream()
                .min(Map.Entry.comparingByKey())
                .map(Map.Entry::getKey)
                .orElse(Index.of());

        T shifted = map.remove(toShift);
        Map<Index, T> updated = new HashMap<>();
        map.forEach((index, element) -> updated.put(index.compute(i -> i - 1), element));
        map.clear();
        map.putAll(updated);
        return shifted;
    }

    /**
     * Adds an element to the start of this vector, moving all existing elements up by one index
     *
     * @param element the element to add
     */
    public void unshift(T element) {
        Map<Index, T> updated = this.map.entrySet().stream()
                .map(e -> Map.entry(e.getKey().compute(i -> i + 1), e.getValue()))
                .collect(Collectors.toMap(Map.Entry::getKey, Map.Entry::getValue));
        map.clear();
        map.putAll(updated);
        set(element, Index.of(0));
    }

    @Override
    public Vector<T> transpose() {
        return new Vector<>(map);
    }

    @Override
    public Vector<T> filter(Predicate<T> predicate) {
        return super.filter(predicate).toVector();
    }

    @Override
    public <S> Vector<S> compute(Function<T, S> computeFunction) {
        return super.compute(computeFunction).toVector();
    }

    @Override
    public <S> Vector<S> computeWithIndices(Function<Map.Entry<Index, T>, S> computeFunction) {
        return super.computeWithIndices(computeFunction).toVector();
    }

    @Override
    public Scalar<T> reduce(T identity, BinaryOperator<T> accumulator, int dimension) {
        return super.reduce(identity, accumulator, dimension).toScalar();
    }

    @Override
    public <S> Scalar<S> reduce(S identity, BiFunction<S, T, S> accumulator, BinaryOperator<S> combiner, int dimension) {
        return super.reduce(identity, accumulator, combiner, dimension).toScalar();
    }

    @Override
    public Vector<T> mask(Tensor<Boolean> mask, T maskedValue) {
        return super.mask(mask, maskedValue).toVector();
    }

    @Override
    public <S, U> Vector<S> piecewise(BiFunction<T, U, S> piecewiseFunction, Tensor<U> other) {
        return super.piecewise(piecewiseFunction, other).toVector();
    }

    @Override
    public Scalar<T> slice(Map<Integer, Long> constraints) {
        return super.slice(constraints).toScalar();
    }

    @Override
    public <S> Vector<S> expect(Class<S> type) {
        return super.expect(type).toVector();
    }

    @Override
    public Matrix<T> extrude(long size) {
        return super.extrude(size).toMatrix();
    }

    @Override
    public Vector<T> extract(Index min, Index max) {
        return super.extract(min, max).toVector();
    }

}
