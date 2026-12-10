// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

package nrl.benchmark;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Base64;
import org.apache.spark.sql.api.java.UDF2;
import scala.collection.Seq;

/** Match NRL's big-endian float32 base64 representation without Python UDFs. */
public final class VectorBase64 implements UDF2<Seq<Object>, Integer, String> {
    @Override
    public String call(Seq<Object> values, Integer expectedDimensions) {
        if (expectedDimensions == null || expectedDimensions <= 0) {
            throw new IllegalArgumentException("Expected dimensions must be positive");
        }
        if (values == null || values.length() != expectedDimensions) {
            throw new IllegalArgumentException(
                "Expected a non-null " + expectedDimensions + "-dimensional embedding"
            );
        }
        ByteBuffer bytes = ByteBuffer.allocate(values.length() * 4).order(ByteOrder.BIG_ENDIAN);
        scala.collection.Iterator<Object> iterator = values.iterator();
        while (iterator.hasNext()) {
            float value = ((Number) iterator.next()).floatValue();
            if (!Float.isFinite(value)) throw new IllegalArgumentException("Embedding contains nonfinite values");
            bytes.putFloat(value);
        }
        return Base64.getEncoder().encodeToString(bytes.array());
    }
}
